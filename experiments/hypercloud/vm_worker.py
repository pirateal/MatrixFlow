#!/usr/bin/env python3
"""Worker-side executor for authenticated, typed HyperCloud VM commands."""
from __future__ import annotations
import hashlib, platform, re, shutil, sys
from pathlib import Path
_STORAGE_PATH=str(Path(__file__).resolve().parents[1]/"distributed_storage")
_NATIVE_VMM_PATH=str(Path(__file__).resolve().parent/"native_vmm")
if _STORAGE_PATH not in sys.path: sys.path.insert(0,_STORAGE_PATH)
if _NATIVE_VMM_PATH not in sys.path: sys.path.insert(0,_NATIVE_VMM_PATH)
from microvm_manager import MicroVmManager, MicroVmManagerError
from vm_disk_checkpoint import CHECKPOINT_KIND, MAX_DISK_BYTES, MIN_DISK_BYTES, checkpoint_stopped_vm
from vm_replica_restore import restore_and_start, GUEST_READY_MARKER
from native_vmm_client import NativeVmmClient

IMAGE_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
VM_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
def host_arch():
    aliases={"amd64":"x86_64","x86_64":"x86_64","arm64":"aarch64","aarch64":"aarch64"}
    return aliases.get(platform.machine().lower(),platform.machine().lower())

class VmWorkerExecutor:
    """Resolve immutable local image IDs; never accept caller-supplied host paths."""
    def __init__(self,image_root,state_root,database,log_root,*,storage_root=None,max_vcpus=4,max_memory_mb=4096,storage_client=None,native_vmm_socket=None):
        self.image_root=Path(image_root).expanduser().resolve()
        self.state_root=Path(state_root).expanduser().resolve()
        self.state_root.mkdir(parents=True,exist_ok=True)
        self.storage_root=Path(storage_root).expanduser().resolve() if storage_root is not None else self.state_root.parent / "storage"
        self.storage_root.mkdir(parents=True,exist_ok=True)
        self.storage_client=storage_client
        self.native_vmm_client=(NativeVmmClient(str(native_vmm_socket))
                                if native_vmm_socket is not None else None)
        self.manager=MicroVmManager(database,log_root,max_total_vcpus=max_vcpus,
                                    max_total_memory_mb=max_memory_mb)
    def native_vmm_status(self):
        """Query the optional local native VMM control endpoint.

        This reports the optional native KVM control endpoint. The fixed native demo guest is explicitly opt-in; normal VM launch/stop continues through the QEMU manager.
        """
        if self.native_vmm_client is None:
            return {"configured":False,"available":False,"backend":"not-configured"}
        result=self.native_vmm_client.query()
        caps=result["capabilities"]
        return {"configured":True,"available":True,"kvm_usable":bool(caps & 1),
                "capabilities":caps,"max_memory_slots":result["max_memory_slots"]}

    def native_vmm_create_empty_vm(self):
        """Create an empty KVM VM descriptor; this does not launch a guest."""
        if self.native_vmm_client is None:
            raise RuntimeError("native VMM endpoint is not configured")
        return self.native_vmm_client.create_vm()

    def native_vmm_destroy_empty_vm(self,vm_handle):
        """Destroy an empty native VM descriptor created by this worker."""
        if self.native_vmm_client is None:
            raise RuntimeError("native VMM endpoint is not configured")
        self.native_vmm_client.destroy_vm(vm_handle)

    def native_vmm_run_demo_guest(self):
        """Run the fixed, bounded native KVM guest and always release its VM."""
        if self.native_vmm_client is None:
            raise RuntimeError("native VMM endpoint is not configured")
        vm_handle=self.native_vmm_client.create_vm()
        try:
            result=self.native_vmm_client.run_demo_guest(vm_handle)
        except Exception:
            try:
                self.native_vmm_client.destroy_vm(vm_handle)
            except Exception:
                pass
            raise
        self.native_vmm_client.destroy_vm(vm_handle)
        return result

    def set_storage_client(self,storage_client):
        """Attach the StorageClient bound to this worker's current authenticated Mux session."""
        if storage_client is None or not callable(getattr(storage_client,"manifest",None)):
            raise ValueError("an authenticated storage client is required")
        self.storage_client=storage_client
    def _image_files(self,image_id):
        if not isinstance(image_id,str) or not IMAGE_RE.fullmatch(image_id):
            raise ValueError("invalid image_id")
        root=self.image_root / image_id
        if root.is_symlink() or not root.is_dir(): raise ValueError("image is not installed on this worker")
        files={}
        for key,name in (("kernel","kernel"),("initramfs","initramfs"),("disk","disk.raw")):
            path=root/name
            if path.is_symlink() or not path.is_file(): raise ValueError("installed image is incomplete")
            resolved=path.resolve()
            if root not in resolved.parents: raise ValueError("image path escapes image root")
            files[key]=resolved
        size=files["disk"].stat().st_size
        if not 1024*1024<=size<=2*1024*1024*1024: raise ValueError("image disk size outside supported range")
        return files
    def inventory(self):
        """Return a path-free, bounded snapshot of local QEMU VM state."""
        records=[]
        for vm in self.manager.list():
            vm_id=vm.get("vm_id")
            if not isinstance(vm_id,str) or not VM_RE.fullmatch(vm_id):
                continue
            spec=vm.get("spec") or {}
            disk_path=spec.get("disk_path")
            try:
                disk_bytes=Path(disk_path).stat().st_size if isinstance(disk_path,str) else 0
            except OSError:
                disk_bytes=0
            records.append({"vm_id":vm_id,"state":"running" if vm.get("running") else "stopped",
                            "disk_bytes":max(0,min(int(disk_bytes),2*1024*1024*1024))})
        return records[:256]
    def stop_all_for_lease_expiry(self):
        """Best-effort cooperative stop of every locally recorded running guest.

        Any failed or unconfirmed stop is returned to the caller for quarantine;
        this is not a substitute for host-level fencing.
        """
        stopped=[]; failures=[]
        for vm in self.manager.list():
            vm_id=vm.get("vm_id")
            if not isinstance(vm_id,str) or not VM_RE.fullmatch(vm_id):
                failures.append({"vm_id":None,"reason":"invalid manager VM identity"})
                continue
            if not vm.get("running"):
                continue
            try:
                result=self.manager.stop(vm_id)
                if result.get("state")!="stopped" or result.get("running"):
                    raise RuntimeError("manager did not confirm stopped state")
                stopped.append(vm_id)
            except Exception as exc:
                failures.append({"vm_id":vm_id,"reason":type(exc).__name__})
        return {"stopped":stopped,"failures":failures,"complete":not failures}

    def reconcile(self,command):
        """Inspect local durable VM state without replaying or mutating a command.

        Returns completed only when process state, immutable spec fields, disk and
        guest-ready serial evidence agree. Missing metadata is not proof of absence
        when a disk side effect remains.
        """
        if not isinstance(command,dict) or not isinstance(command.get("payload"),dict):
            raise ValueError("reconciliation requires a typed VM command")
        operation=command.get("operation"); payload=command["payload"]
        if operation=="restore":
            command_id=command.get("command_id")
            if not isinstance(command_id,str) or not command_id.startswith("vmcmd-"):
                raise ValueError("invalid restore command identity")
            expected_vm_id="vm-"+command_id.removeprefix("vmcmd-")
            expected={"source_vm_id","blob_id","image_id","architecture","vcpus",
                      "memory_mb","acceleration","timeout_seconds"}
            if set(payload)!=expected:
                raise ValueError("restore reconciliation payload schema is invalid")
            if self.storage_client is None:
                return {"outcome":"ambiguous","reason":"authenticated storage client is unavailable"}
            disk=self.state_root/(expected_vm_id+".raw")
            try:
                vm=self.manager.status(expected_vm_id)
            except KeyError:
                return {"outcome":"ambiguous","reason":"restore manager record is absent; disk side effects may remain"}
            if vm.get("vm_id")!=expected_vm_id:
                return {"outcome":"ambiguous","reason":"manager record identity differs from command-derived VM identity"}
            spec=vm.get("spec") or {}
            expected_spec={"architecture":payload.get("architecture"),"vcpus":payload.get("vcpus"),
                           "memory_mb":payload.get("memory_mb"),"acceleration":payload.get("acceleration"),
                           "timeout_seconds":payload.get("timeout_seconds"),"network":"none"}
            if any(spec.get(key)!=value for key,value in expected_spec.items()):
                return {"outcome":"ambiguous","reason":"restored VM specification differs from command"}
            try:
                image_files=self._image_files(payload["image_id"])
            except (OSError,ValueError):
                return {"outcome":"ambiguous","reason":"restored VM image is no longer verifiable"}
            if (spec.get("kernel_path")!=str(image_files["kernel"])
                or spec.get("initramfs_path")!=str(image_files["initramfs"])):
                return {"outcome":"ambiguous","reason":"restored VM boot image differs from installed allowlisted image"}
            disk_path=spec.get("disk_path")
            if (not isinstance(disk_path,str) or Path(disk_path)!=disk
                or disk.is_symlink() or not disk.is_file()):
                return {"outcome":"ambiguous","reason":"restored disk identity or file is not verifiable"}
            try:
                manifest=self.storage_client.manifest(payload["blob_id"])
                metadata=manifest.get("metadata") or {}
                size=manifest.get("total_size")
                digest=metadata.get("disk_sha256")
                if (not manifest.get("complete") or metadata.get("kind")!=CHECKPOINT_KIND
                    or metadata.get("source_vm_id")!=payload["source_vm_id"]
                    or metadata.get("guest_architecture")!=payload["architecture"]
                    or metadata.get("size_bytes")!=size or type(size) is not int
                    or not MIN_DISK_BYTES<=size<=MAX_DISK_BYTES
                    or type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}",digest)):
                    return {"outcome":"ambiguous","reason":"checkpoint manifest identity or digest is invalid"}
                verified=self.storage_client.verify(payload["blob_id"])
                if (not verified.get("verified") or verified.get("sha256")!=digest
                    or verified.get("size_bytes")!=size or disk.stat().st_size!=size):
                    return {"outcome":"ambiguous","reason":"checkpoint replica or restored disk size failed verification"}
                hasher=hashlib.sha256()
                with disk.open("rb") as stream:
                    for block in iter(lambda:stream.read(1024*1024),b""):
                        hasher.update(block)
                if hasher.hexdigest()!=digest:
                    return {"outcome":"ambiguous","reason":"restored disk digest differs from checkpoint"}
                log_path=Path(vm.get("log_path",""))
                if not log_path.is_file() or GUEST_READY_MARKER not in log_path.read_text(errors="replace"):
                    return {"outcome":"ambiguous","reason":"restored guest-ready serial evidence is absent"}
                if vm.get("state")!="running" or not vm.get("running"):
                    return {"outcome":"ambiguous","reason":"restored guest is not currently running"}
            except Exception:
                return {"outcome":"ambiguous","reason":"checkpoint or local restore evidence could not be reverified"}
            return {"outcome":"completed","result":{"vm_id":expected_vm_id,
                "source_vm_id":payload["source_vm_id"],"blob_id":payload["blob_id"],
                "worker_architecture":payload["architecture"],"guest_architecture":payload["architecture"],
                "disk_bytes":size,"sha256":digest,"verified":True,"guest_boot_verified":True,
                "state":"running","network":"none"}}
        if operation=="create":
            command_id=command.get("command_id")
            if not isinstance(command_id,str) or not command_id.startswith("vmcmd-"):
                raise ValueError("invalid VM command identity")
            vm_id="vm-"+command_id.removeprefix("vmcmd-")
            disk=self.state_root/(vm_id+".raw")
            try:
                vm=self.manager.status(vm_id)
            except KeyError:
                if disk.exists():
                    return {"outcome":"ambiguous","reason":"VM metadata is missing but a disk side effect exists"}
                return {"outcome":"not_executed","reason":"VM metadata and deterministic disk are absent"}
            spec=vm.get("spec") or {}
            expected={"architecture":payload.get("architecture"),"vcpus":payload.get("vcpus"),
                      "memory_mb":payload.get("memory_mb"),"acceleration":payload.get("acceleration"),
                      "network":"none"}
            if any(spec.get(key)!=value for key,value in expected.items()):
                return {"outcome":"ambiguous","reason":"recorded VM specification differs from command"}
            disk_path=spec.get("disk_path")
            if not isinstance(disk_path,str) or Path(disk_path).resolve()!=disk.resolve() or not disk.is_file():
                return {"outcome":"ambiguous","reason":"VM disk identity or file is not verifiable"}
            try:
                log_path=Path(vm.get("log_path",""))
                log_text=log_path.read_text(errors="replace")
            except OSError:
                return {"outcome":"ambiguous","reason":"serial log is unavailable"}
            if GUEST_READY_MARKER not in log_text:
                return {"outcome":"ambiguous","reason":"guest-ready marker is absent"}
            if vm.get("state")!="running" or not vm.get("running"):
                return {"outcome":"ambiguous","reason":"guest booted previously but is not currently running"}
            return {"outcome":"completed","result":{"vm_id":vm_id,"state":"running",
                    "disk_bytes":disk.stat().st_size,"guest_boot_verified":True}}
        if operation=="stop":
            vm_id=payload.get("vm_id")
            if not isinstance(vm_id,str) or not VM_RE.fullmatch(vm_id):
                raise ValueError("invalid stop VM identity")
            try:
                vm=self.manager.status(vm_id)
            except KeyError:
                return {"outcome":"ambiguous","reason":"VM metadata is missing; stop outcome cannot be proven"}
            if vm.get("state")=="stopped" and not vm.get("running"):
                return {"outcome":"completed","result":{"vm_id":vm_id,"state":"stopped"}}
            return {"outcome":"ambiguous","reason":"VM is not proven stopped"}
        return {"outcome":"ambiguous","reason":"operation has no safe local reconciliation proof"}

    def execute(self,command):
        if not isinstance(command,dict): raise ValueError("VM command must be an object")
        operation=command.get("operation"); payload=command.get("payload")
        if not isinstance(payload,dict): raise ValueError("VM command payload missing")
        if operation=="create":
            allowed={"image_id","architecture","vcpus","memory_mb","acceleration","timeout_seconds"}
            if set(payload)!=allowed: raise ValueError("create payload contains missing or unsupported fields")
            arch=payload.get("architecture")
            if arch!=host_arch(): raise ValueError("VM guest architecture must match worker architecture")
            image=self._image_files(payload.get("image_id"))
            vm_id="vm-"+command["command_id"].removeprefix("vmcmd-")
            if not VM_RE.fullmatch(vm_id): raise ValueError("invalid generated VM identity")
            disk=self.state_root/(vm_id+".raw")
            if disk.exists(): raise ValueError("VM disk already exists; refusing overwrite")
            shutil.copyfile(image["disk"],disk)
            spec={"vm_id":vm_id,"architecture":arch,"vcpus":payload.get("vcpus"),
                  "memory_mb":payload.get("memory_mb"),"kernel_path":str(image["kernel"]),
                  "initramfs_path":str(image["initramfs"]),"disk_path":str(disk),
                  "acceleration":payload.get("acceleration"),"timeout_seconds":payload.get("timeout_seconds"),
                  "network":"none"}
            try:
                vm=self.manager.start(spec)
            except Exception:
                try: disk.unlink()
                except OSError: pass
                raise
            return {"vm_id":vm_id,"state":vm["state"],"worker_architecture":host_arch(),
                    "guest_architecture":arch,"vcpus":payload["vcpus"],
                    "memory_mb":payload["memory_mb"],"acceleration":payload["acceleration"],
                    "disk_bytes":disk.stat().st_size}
        if operation=="restore":
            allowed={"source_vm_id","blob_id","image_id","architecture","vcpus","memory_mb","acceleration","timeout_seconds"}
            if set(payload)!=allowed: raise ValueError("restore payload contains missing or unsupported fields")
            if self.storage_client is None:
                raise ValueError("restore requires a StorageClient from the authenticated Mux session")
            arch=payload.get("architecture")
            if arch!=host_arch(): raise ValueError("VM guest architecture must match worker architecture")
            command_id=command.get("command_id")
            if not isinstance(command_id,str) or not command_id.startswith("vmcmd-"):
                raise ValueError("restore command identity is invalid")
            new_vm_id="vm-"+command_id.removeprefix("vmcmd-")
            return restore_and_start(
                self.storage_client,self.manager,self.image_root,self.state_root,
                blob_id=payload["blob_id"],source_vm_id=payload["source_vm_id"],
                new_vm_id=new_vm_id,image_id=payload["image_id"],host_architecture=arch,
                vcpus=payload["vcpus"],memory_mb=payload["memory_mb"],
                acceleration=payload["acceleration"],timeout_seconds=payload["timeout_seconds"])
        if operation=="stop":
            if set(payload)!={"vm_id"}: raise ValueError("stop payload contains missing or unsupported fields")
            vm_id=payload.get("vm_id")
            if not isinstance(vm_id,str) or not VM_RE.fullmatch(vm_id): raise ValueError("invalid vm_id")
            vm=self.manager.stop(vm_id)
            return {"vm_id":vm_id,"state":vm["state"]}
        if operation=="checkpoint":
            if set(payload)!={"vm_id","chunk_size"}: raise ValueError("checkpoint payload contains missing or unsupported fields")
            vm_id=payload.get("vm_id")
            chunk_size=payload.get("chunk_size")
            if not isinstance(vm_id,str) or not VM_RE.fullmatch(vm_id): raise ValueError("invalid vm_id")
            if type(chunk_size) is not int or not 64*1024<=chunk_size<=16*1024*1024:
                raise ValueError("checkpoint chunk_size must be 64 KiB..16 MiB")
            result=checkpoint_stopped_vm(self.manager,vm_id,self.state_root,self.storage_root,chunk_size=chunk_size)
            return {"vm_id":vm_id,"blob_id":result["blob_id"],"sha256":result["sha256"],
                    "size_bytes":result["size_bytes"],"guest_architecture":result["guest_architecture"],
                    "verified":result["verified"]}
        raise ValueError("unsupported VM command operation")
