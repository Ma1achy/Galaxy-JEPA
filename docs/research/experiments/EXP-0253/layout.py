"""Actual sparse-prefix serializer, immutable positive tau columns and f32 decoder."""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
from scipy.special import ndtr

@dataclass
class PrefixTile:
    ys: np.ndarray
    xs: np.ndarray
    owners: np.ndarray
    ranks: np.ndarray
    knots: np.ndarray
    values: np.ndarray | None
    fallback: bool

class Layout:
    def __init__(self,name,design,xx,yy,active,clouds,eye,columns):
        self.name,self.design=name,design
        self.eye,self.sign=eye,-np.sign(eye)
        self.clouds,self.columns=clouds,columns
        self.tile_size=design["sky_tile"]
        self.nt=math.ceil(xx.shape[0]/self.tile_size)
        self.adaptive=name.startswith("adaptive")
        self.half=name.endswith("half")
        self.uniform_step=.04 if name.startswith("fine-uniform") else .10
        self.low,self.high=design["fixed_depth_range"]
        self.tiles={}
        self.directory=np.zeros((self.nt*self.nt,4),dtype="<u4")
        self.masks=bytearray()
        self.depths=bytearray()
        self.values=bytearray()
        self.fallback_lists=bytearray()
        self.max_omitted_tau=0.
        self.build_evals=0
        self.owner_bound_evals=0
        self.query_stats={key:0 for key in ("positive_emitter_pixel_nodes","transparent_pixel_nodes",
                         "resident_pixel_nodes","fallback_pixel_nodes","exact_fallback_owner_evaluations",
                         "shared_depth_search_comparisons","unshared_comparison_upper_bound",
                         "f32_or_paired_half_prefix_word_reads","tile_directory_visits")}
        for tile_y in range(self.nt):
            for tile_x in range(self.nt):
                a,b=tile_y*16,tile_x*16
                ys,xs=np.nonzero(active[a:a+16,b:b+16])
                ys,xs=ys+a,xs+b
                if len(ys)==0 or not clouds:
                    continue
                mu,full,w=columns(clouds,xx[ys,xs],yy[ys,xs])
                bound=np.max(full,axis=1)
                self.owner_bound_evals+=len(clouds)*len(ys)
                own=np.flatnonzero(bound>=design["tau_drop_owner_tile_threshold"])
                omitted=float(np.sum(bound[bound<design["tau_drop_owner_tile_threshold"]]))
                self.max_omitted_tau=max(self.max_omitted_tau,omitted)
                if not len(own):
                    continue
                mu,full,w=mu[own],full[own],w[own]
                knots=self.make_knots(self.sign*mu,w)
                ranks=np.full((16,16),-1,dtype=np.int16)
                ranks[ys-a,xs-b]=np.arange(len(xs))
                flags=0
                index=tile_y*self.nt+tile_x
                if len(knots)>design["adaptive"]["maximum_knots_per_tile"] and self.adaptive:
                    offset=self.append(self.fallback_lists,np.asarray(own,dtype="<u4").tobytes())
                    flags=2 << 28
                    self.directory[index]=[0,offset,0,(len(own)<<9)|flags]
                    self.tiles[(tile_y,tile_x)]=PrefixTile(ys,xs,own,ranks,knots,None,True)
                    continue
                xmask=np.array([sum(1<<int(j) for j in np.flatnonzero(ranks[i]>=0)) for i in range(16)],dtype="<u2")
                rank_base=np.cumsum(np.r_[0,(ranks>=0).sum(axis=1)[:-1]]).astype("<u2")
                at=self.append(self.masks,xmask.tobytes()+rank_base.tobytes())
                if self.adaptive:
                    dt=self.append(self.depths,knots.tobytes())
                else:
                    dt=0
                out=self.tau(knots,mu,full,w).T
                self.build_evals+=len(own)*len(ys)*len(knots)
                dtype="<f2" if self.half else "<f4"
                arr=np.asarray(out,dtype=dtype)
                assert np.isfinite(arr).all() and np.min(arr)>=0 and np.all(np.diff(arr.astype(np.float64),axis=1)>=0)
                ptr=self.append(self.values,arr.tobytes())
                flags=(1<<28)|((1<<29) if self.half else 0)
                self.directory[index]=[at,dt,ptr,len(ys)|(len(knots)<<9)|flags]
                self.tiles[(tile_y,tile_x)]=PrefixTile(ys,xs,own,ranks,knots,arr,False)
        self.payload=[self.directory.tobytes(),bytes(self.masks),bytes(self.depths),bytes(self.values),bytes(self.fallback_lists)]
        self.value_words=np.frombuffer(self.payload[3],dtype="<u4")
        self.fallback_words=np.frombuffer(self.payload[4],dtype="<u4")
        for (ty,tx),t in self.tiles.items():
            at,sep,ptr,encoded=self.directory[ty*self.nt+tx]
            if t.fallback:
                decoded=self.fallback_words[sep//4:sep//4+((encoded>>9)&0x1ff)]
                assert np.array_equal(decoded,t.owners)
            else:
                if self.adaptive:
                    decoded_depths=np.frombuffer(self.payload[2],offset=sep,count=len(t.knots),dtype="<f4")
                    assert np.array_equal(decoded_depths,t.knots)
                bitrows=np.frombuffer(self.payload[1],offset=at,count=32,dtype="<u2")
                for j in range(len(t.xs)):
                    y,x=t.ys[j]-16*ty,t.xs[j]-16*tx
                    assert ((int(bitrows[y])>>int(x))&1)
                    rank=int(bitrows[16+y])+(int(bitrows[y])&((1<<int(x))-1)).bit_count()
                    assert rank==j

    @staticmethod
    def append(stream,raw):
        pos=len(stream)
        assert pos%16==0
        stream.extend(raw)
        stream.extend(bytes((-len(stream))%16))
        return pos

    def make_knots(self,signed,w):
        if not self.adaptive:
            return np.linspace(self.low,self.high,round((self.high-self.low)/self.uniform_step)+1,dtype="<f4")
        sections=[[self.low,self.high]]
        a=self.design["adaptive"]
        for row,sg in zip(signed,w):
            low=max(self.low,float(row.min()-a["tail_sigma"]*sg))
            high=min(self.high,float(row.max()+a["tail_sigma"]*sg))
            if high>low:
                step=min(a["maximum_step"],a["step_per_conditional_sigma"]*sg)
                sections.append(np.linspace(low,high,math.ceil((high-low)/step)+1))
        return np.unique(np.concatenate(sections).astype("<f4"))

    def tau(self,knots,mu,full,w):
        raw=(knots[:,None,None]-self.sign*mu[None,:,:])/w[None,:,None]
        start=ndtr((-abs(self.eye)-self.sign*mu)/w[:,None])
        return np.sum(full[None,:,:]*np.maximum(ndtr(raw)-start[None,:,:],0.),axis=1)

    def evaluate(self,xs,ys,z_nodes,xx,yy):
        out=np.zeros((len(z_nodes),len(ys)),dtype=np.float32)
        coords=np.column_stack((ys//16,xs//16))
        bins,which=np.unique(coords,axis=0,return_inverse=True)
        covered_nodes=len(z_nodes)*len(ys)
        z=(z_nodes*self.sign).astype(np.float32)
        assert np.all(z>=self.low) and np.all(z<=self.high)
        self.query_stats["positive_emitter_pixel_nodes"]+=covered_nodes
        for k,(ty,tx) in enumerate(bins):
            group=np.flatnonzero(which==k)
            ray_count=len(group)
            loc=(ty,tx)
            t=self.tiles.get(loc)
            self.query_stats["tile_directory_visits"]+=1
            query_n=ray_count*len(z)
            if t is None:
                self.query_stats["transparent_pixel_nodes"]+=query_n
                continue
            if t.fallback:
                self.query_stats["fallback_pixel_nodes"]+=query_n
                self.query_stats["exact_fallback_owner_evaluations"]+=query_n*len(t.owners)
                mu,full,w=self.columns([self.clouds[i] for i in t.owners],xx[ys[group],xs[group]],yy[ys[group],xs[group]])
                out[:,group]=self.tau(z,mu,full,w).astype(np.float32)
                continue
            index=t.ranks[ys[group]-16*ty,xs[group]-16*tx]
            assert np.all(index>=0)
            if self.adaptive:
                pos=[]
                compares=0
                for value in z:
                    lo,hi=0,len(t.knots)
                    while lo<hi:
                        mid=(lo+hi)//2
                        compares+=1
                        if value<t.knots[mid]:
                            hi=mid
                        else:
                            lo=mid+1
                    pos.append(lo-1)
                start=np.array(pos)
                self.query_stats["shared_depth_search_comparisons"]+=compares
                self.query_stats["unshared_comparison_upper_bound"]+=compares*ray_count
            else:
                start=np.floor((z-np.float32(self.low))/np.float32(self.uniform_step)).astype(int)
                # A literal f32 boundary can undershoot one region; ensure it
                # brackets the exact encoded nodes using the neighboring pair.
                start=np.clip(start,0,len(t.knots)-2)
                start=np.minimum(start+(z>t.knots[start+1]),len(t.knots)-2)
                start=np.maximum(start-(z<t.knots[start]),0)
            j=np.clip(start,0,len(t.knots)-2)
            z0,z1=t.knots[j],t.knots[j+1]
            f=np.clip((z-z0)/(z1-z0),0.,1.)
            ptr=self.directory[ty*self.nt+tx,2]
            pixel_index=index[None,:]*len(t.knots)+j[:,None]
            if self.half:
                absolute=ptr//2+pixel_index
                odd=(absolute&1)!=0
                first=self.value_words[absolute//2]
                above=np.empty_like(first)
                above[~odd]=first[~odd]
                above[odd]=self.value_words[absolute[odd]//2+1]
                raw0=((first>>((absolute&1)*16))&0xffff).astype("<u2")
                raw1=((above>>((~odd).astype(np.uint32)*16))&0xffff).astype("<u2")
                v0=raw0.view("<f2").astype(np.float32)
                v1=raw1.view("<f2").astype(np.float32)
            else:
                absolute=ptr//4+pixel_index
                v0=self.value_words[absolute].view("<f4")
                v1=self.value_words[absolute+1].view("<f4")
            interp=np.clip(v0+f[:,None]*(v1-v0),v0,v1)
            assert np.isfinite(interp).all() and np.min(interp)>=0
            out[:,group]=interp
            self.query_stats["resident_pixel_nodes"]+=query_n
            if self.half:
                linear=index[None,:]*len(t.knots)+j[:,None]
                reads=query_n+int(np.count_nonzero(linear&1))
            else:
                reads=2*query_n
            self.query_stats["f32_or_paired_half_prefix_word_reads"]+=reads
        return out

    def report(self):
        retained=[t for t in self.tiles.values() if not t.fallback]
        overflow=[t for t in self.tiles.values() if t.fallback]
        lens=[len(t.knots) for t in retained]
        over=[len(t.knots) for t in overflow]
        assert (self.query_stats["transparent_pixel_nodes"]+self.query_stats["resident_pixel_nodes"]
                +self.query_stats["fallback_pixel_nodes"])==self.query_stats["positive_emitter_pixel_nodes"]
        metrics={"serialized_bytes_by_stream":dict(zip(("directory","rank_masks","adaptive_knots","tau","exact_lists"),map(len,self.payload))),
                 "serialized_bytes_total":sum(map(len,self.payload)),
                 "gpu_directory_tiles":len(self.directory),"resident_tiles":len(retained),"fallback_tiles":len(overflow),
                 "empty_or_transparent_tiles":len(self.directory)-len(self.tiles),
                 "resident_positive_sky_rays":sum(len(t.xs) for t in retained),
                 "fallback_positive_sky_rays":sum(len(t.xs) for t in overflow),
                 "resident_knots_min_median_max":[min(lens),float(np.median(lens)),max(lens)] if lens else [],
                 "overflow_requested_knots_min_max":[min(over),max(over)] if over else [],
                 "prefix_build_finite_owner_node_evaluations":self.build_evals,
                 "owner_tile_bound_evaluations":self.owner_bound_evals,
                 "maximum_conservative_dropped_tau":self.max_omitted_tau,
                 "query_operations":self.query_stats,
                 "payload_sha256":hashlib.sha256(b"".join(self.payload)).hexdigest()}
        return metrics
