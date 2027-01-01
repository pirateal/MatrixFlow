#!/usr/bin/env python3
"""Worker-side executor for authenticated, typed HyperCloud VM commands."""
from __future__ import annotations
import platform, re, shutil, sys
from pathlib import Path
_STORAGE_PATH=str(Path(__file__).resolve().parents[1]/"distributed_storage")
if _STORAGE_PATH not in sys.path: sys.path.insert(0,_STORAGE_PATH)
from microvm_manager import MicroVmManager, MicroVmManagerError
from vm_disk_checkpoint import checkpoint_stopped_vm
from vm_replica_restore import restore_and_start

IMAGE_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
VM_RE=re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
def host_arch():
    aliases={"amd64":"x86_64","x86_64":"x86_64","arm64":"aarch64","aarch64":"aarch64"}
    return aliases.get(platform.machine().lower(),platform.machine().lower())

class VmWorkerExecutor:
    """Resolve immutable local image IDs; never accept caller-supplied host paths."""
    def __init__(self,image_root,state_root,database,log_root,*,storage_root=None,max_vcpus=4,max_memory_mb=4096,storage_client=None):
        self.image_root=Path(image_root).expanduser().resolve()
        self.state_root=Path(state_root).expanduser().resolve()
        self.state_root.mkdir(parents=True,exist_ok=True)
        self.storage_root=Path(storage_root).expanduser().resolve() if storage_root is not None else self.state_root.parent / "storage"
        self.storage_root.mkdir(parents=True,exist_ok=True)
        self.storage_client=storage_client
        self.manager=MicroVmManager(database,log_root,max_total_vcpus=max_vcpus,
                                    max_total_memory_mb=max_memory_mb)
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
