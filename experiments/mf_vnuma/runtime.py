"""MF-vNUMA v0.1 page-based shared-memory reference model."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import threading, time
PAGE_SIZE=4096

@dataclass
class NodeStats:
    local_reads:int=0
    remote_reads:int=0
    remote_read_bytes:int=0
    ownership_transfers:int=0
    invalidations_sent:int=0
    invalidations_received:int=0
    bytes_written:int=0

class DistributedAddressSpace:
    """Global byte address space; single-writer/multiple-reader coherence."""
    def __init__(self,nodes=8,page_size=PAGE_SIZE):
        if nodes<1 or page_size<256 or page_size&(page_size-1): raise ValueError("invalid topology/page size")
        self.nodes,self.page_size=nodes,page_size
        self.pages={}; self.owners={}; self.cache=[{} for _ in range(nodes)]
        self.stats_by_node=[NodeStats() for _ in range(nodes)]
        self.size=0; self.lock=threading.RLock()
    def _node(self,n):
        if not isinstance(n,int) or not 0<=n<self.nodes: raise ValueError("invalid node")
    def _page(self,p):
        if p not in self.pages:
            self.pages[p]=bytearray(self.page_size); self.owners[p]=p%self.nodes
        return self.pages[p]
    def allocate(self,size,fill=0):
        if size<0 or not 0<=fill<=255: raise ValueError("invalid allocation")
        with self.lock:
            start,end=self.size,self.size+size
            for p in range(start//self.page_size,(end-1)//self.page_size+1) if size else ():
                page=self._page(p); lo=max(start,p*self.page_size)-p*self.page_size
                hi=min(end,(p+1)*self.page_size)-p*self.page_size
                page[lo:hi]=bytes([fill])*(hi-lo)
            self.size=end
            return start
    def read(self,node,address,length):
        self._node(node)
        if address<0 or length<0 or address+length>self.size: raise ValueError("read out of bounds")
        out=bytearray()
        with self.lock:
            pos,left=address,length
            while left:
                p,off=divmod(pos,self.page_size); n=min(left,self.page_size-off)
                cached=self.cache[node].get(p)
                if cached is None:
                    if self.owners[p]==node: self.stats_by_node[node].local_reads+=1
                    else:
                        self.stats_by_node[node].remote_reads+=1
                        self.stats_by_node[node].remote_read_bytes+=self.page_size
                    cached=bytes(self._page(p)); self.cache[node][p]=cached
                out.extend(cached[off:off+n]); pos+=n; left-=n
        return bytes(out)
    def write(self,node,address,data):
        self._node(node); data=bytes(data)
        if address<0 or address+len(data)>self.size: raise ValueError("write out of bounds")
        with self.lock:
            pos,src,left=address,0,len(data)
            while left:
                p,off=divmod(pos,self.page_size); n=min(left,self.page_size-off)
                page=self._page(p); st=self.stats_by_node[node]
                if self.owners[p]!=node:
                    st.ownership_transfers+=1; st.remote_read_bytes+=self.page_size
                    self.owners[p]=node
                for peer in range(self.nodes):
                    if peer!=node and p in self.cache[peer]:
                        del self.cache[peer][p]; st.invalidations_sent+=1
                        self.stats_by_node[peer].invalidations_received+=1
                page[off:off+n]=data[src:src+n]; self.cache[node][p]=bytes(page)
                st.bytes_written+=n; pos+=n; src+=n; left-=n
    def report(self):
        with self.lock:
            return {"nodes":self.nodes,"page_size":self.page_size,"allocated_bytes":self.size,
              "allocated_pages":len(self.pages),"cache_pages":[len(c) for c in self.cache],
              "coherence":"single-writer/multiple-reader; invalidate-on-write",
              "per_node":{str(i):asdict(s) for i,s in enumerate(self.stats_by_node)}}

class DistributedExecutor:
    """Node-pinned local thread pools; later replace pools with remote workers."""
    def __init__(self,nodes=8,threads_per_node=1):
        if nodes<1 or threads_per_node<1: raise ValueError("invalid executor topology")
        self.nodes,self.threads_per_node=nodes,threads_per_node
        self.pools=[ThreadPoolExecutor(max_workers=threads_per_node) for _ in range(nodes)]
        self.counts=[0]*nodes
    def submit(self,node,fn,*args,**kwargs):
        if not 0<=node<self.nodes: raise ValueError("invalid node")
        self.counts[node]+=1
        return self.pools[node].submit(fn,*args,**kwargs)
    def map_round_robin(self,fn,items):
        fs=[self.submit(i%self.nodes,fn,x) for i,x in enumerate(items)]
        return [f.result() for f in fs]
    def report(self):
        return {"nodes":self.nodes,"threads_per_node":self.threads_per_node,
                "configured_threads":self.nodes*self.threads_per_node,"tasks_per_node":self.counts}
    def close(self):
        for p in self.pools:p.shutdown(wait=True)

def benchmark(nodes=8,pages=64):
    mem=DistributedAddressSpace(nodes); base=mem.allocate(pages*PAGE_SIZE); t=time.perf_counter()
    for p in range(pages):
        owner=p%nodes; addr=base+p*PAGE_SIZE
        mem.write(owner,addr,p.to_bytes(4,"little"))
        for peer in range(nodes):
            if peer!=owner: mem.read(peer,addr,4)
        writer=(owner+1)%nodes; mem.write(writer,addr,(p+1).to_bytes(4,"little"))
        assert mem.read(owner,addr,4)==(p+1).to_bytes(4,"little")
    return {"benchmark":"mf-vnuma-page-exchange","pages":pages,
      "operations":pages*(nodes+2),"elapsed_ms":round((time.perf_counter()-t)*1000,3),
      "memory":mem.report()}
