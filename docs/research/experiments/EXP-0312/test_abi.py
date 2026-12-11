import os
from pathlib import Path
import re
import struct
import tempfile
import unittest

from abi import EVENT, PLAN_BYTES, TERMINAL, build_plan, parse_observation, parse_plan
from generate import checked, generate

SIDE=448
N=(SIDE//16)**2


def census(groups=None):
    # tile 0 has two multi entries and one single; tile 29 one multi.
    groups=groups or {0:(2,1,3,3),29:(1,0,1,1)}
    words=[0]*(5*N)
    offset=0
    for t in range(N):
        words[4*N+t]=offset
        if t in groups:
            multi,single,cap,cursor=groups[t]
            words[2*t:2*t+2]=[multi,single]
            words[2*N+t]=(min(cap,cursor)<<13)|cap
            words[3*N+t]=cursor
            offset+=cap
    return struct.pack(f"<{len(words)}I",*words)


def changed_word(raw, offset, value):
    copy=bytearray(raw)
    struct.pack_into("<I",copy,offset,value)
    return bytes(copy)


def event(flags,q=0.,qmax=0.,tau=0.,source=(0.,0.,0.),interior=(0.,0.,0.),
          received=(0.,0.,0.),trans=(1.,1.,1.)):
    return EVENT.pack(flags,q,qmax,tau,*source,trans[0],*interior,trans[1],*received,trans[2])


def terminal(rgb,tau,trans,overdraw):
    return TERMINAL.pack(*rgb,tau,*trans,overdraw)


class WitnessTests(unittest.TestCase):
    def test_uniform_shader_offsets_and_deduplicated_tiles(self):
        native=census()
        plan=build_plan(SIDE,10,native,[(19,18),(1,1),(2,1)])
        packed=plan.pack()
        self.assertEqual(len(packed),2176)
        self.assertEqual(parse_plan(packed,native),plan)
        self.assertEqual([t.index for t in plan.tiles],[0,29])
        self.assertEqual([r.first_event for r in plan.rays],[0,3,6])
        self.assertEqual(plan.event_count,7)
        self.assertEqual(struct.unpack_from("<4I",packed,32),(0,0,0,2))
        self.assertEqual(struct.unpack_from("<4I",packed,32+32*13),(17,0,3,0))

    def test_malformed_or_aliasing_shader_descriptors_are_rejected(self):
        native=census()
        plan=build_plan(SIDE,10,native,[(1,1),(2,1),(19,18)]).pack()
        ray_base=32+32*13
        for index,val in [(8,14), (16,96736), (32+52,4096),
                          (ray_base+20,0), (ray_base+16,17),
                          (ray_base+28,1), (PLAN_BYTES-4,7)]:
            with self.subTest(offset=index,value=val), self.assertRaises(ValueError):
                parse_plan(changed_word(plan,index,val),native)

    def test_thinned_and_overfilled_tile_fail_before_plan(self):
        for rows in [(2,1,2,3),(2,1,3,2),(1537,1025,2562,2562)]:
            with self.subTest(rows=rows),self.assertRaisesRegex(ValueError,"Incomplete or thinned"):
                build_plan(SIDE,4000,census({0:rows}),[(1,1)])

    def test_reject_overlapping_nonadjacent_selected_tile_spans(self):
        raw=changed_word(census(),4*(4*N+29),1)
        with self.assertRaisesRegex(ValueError,"overflow or overlap"):
            build_plan(SIDE,10,raw,[(1,1),(19,18)])

    def test_signed_native_terms_and_opacity_suffix_close(self):
        plan=build_plan(SIDE,10,census(),[(1,1)])
        pack={0:struct.pack("<3I",1<<19|2,2<<19|3,3<<19|4)}
        data=(event(2)
              +event(8,q=.5,qmax=6.,tau=8.,source=(-2.,2.,0.),interior=(-1.,1.,0.),received=(-1.,1.,0.))
              + bytes(EVENT.size))
        stock=terminal((-1.,1.,0.),8.,(2.**-12,2.**-12,2.**-12),1)
        parsed,=parse_observation(plan,data,stock,stock,pack)
        self.assertEqual(len(parsed),2)
        self.assertEqual(parsed[1][1].delivered,(-1,1,0))

    def test_trace_and_stock_gates_reject_malformed_state(self):
        plan=build_plan(SIDE,10,census(),[(1,1)])
        words={0:struct.pack("<3I",1<<19|2,2<<19|3,3<<19|4)}
        none=bytes(EVENT.size)
        point=event(6,q=.5,qmax=6.,source=(1.,2.,3.),interior=(1.,2.,3.),received=(1.,2.,3.))
        valid=point+event(1,q=2.,qmax=1.)+event(3,q=2.,qmax=1.)
        stock=terminal((1.,2.,3.),0.,(1.,1.,1.),1)
        for data,other_side,alternative,pattern in [
            (valid,terminal((1.,2.,4.),0.,(1.,1.,1.),1),words,"terminal bytes"),
            (point+none+event(2),stock,words,"visited row after"),
            (point+none+none,stock,words,"unvisited suffix"),
            (changed_word(valid,EVENT.size+4,0x7fc00000),stock,words,"Nonfinite"),
            (event(16|6,q=.5,qmax=6.)+event(2)+event(2),stock,words,"Unknown state"),
            (event(2,source=(1.,0.,0.))+event(2)+event(2),stock,words,"rejected source"),
            (event(6)+event(2)+event(2),stock,words,"summation closure"),
            (event(6,source=(2.,2.,3.),interior=(2.,2.,3.),received=(1.,2.,3.))+event(2)+event(2),
             stock,words,"foreground product"),
            (valid,stock,{0:struct.pack("<3I",1<<19|2,2<<19|2,3<<19|4)},"duplicate slot"),
            (valid,stock,{0:struct.pack("<3I",1<<19|2,2<<19|3,3<<19|11)},"duplicate slot"),
        ]:
            with self.subTest(pattern=pattern),self.assertRaisesRegex(ValueError,pattern):
                parse_observation(plan,data,other_side,stock,alternative)

    def test_reject_transmission_drop_after_zero_tau_and_impossible_overdraw(self):
        plan=build_plan(SIDE,10,census(),[(1,1)])
        words={0:struct.pack("<3I",1<<19|2,2<<19|3,3<<19|4)}
        clear=(1.,1.,1.)
        reduced=(.5,.5,.5)
        no_contribution=(0.,0.,0.)
        transparent=event(6,q=.5,qmax=1.,source=(1.,1.,1.),
                          interior=(1.,1.,1.),received=(1.,1.,1.))
        shaded=event(6,q=.5,qmax=1.,source=(1.,1.,1.),
                     interior=(1.,1.,1.),received=(.5,.5,.5),trans=reduced)
        for data,stock,reason in [
            (event(2)+shaded+event(2,trans=reduced),
             terminal((.5,.5,.5),0.,reduced,1),"Foreground transmission changed after a zero-tau"),
            (transparent+event(2)+event(2),terminal((1.,1.,1.),0.,reduced,1),
             "Terminal transmission changed after a zero-tau"),
            (transparent+event(2)+event(2),terminal((1.,1.,1.),0.,clear,2),"overdraw"),
            (event(6,tau=1.)+event(2)+event(2),terminal(no_contribution,1.,clear,1),"native opacity branch"),
        ]:
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):
                parse_observation(plan,data,stock,stock,words)
        # The generic branch increments overdraw before its internal cluster-fade continue.
        stock=terminal(no_contribution,0.,clear,1)
        parsed,=parse_observation(plan,event(10)+event(2)+event(2),stock,stock,words)
        self.assertEqual(parsed[0][1].flags,10)

    def test_derived_shader_keeps_original_accumulators_and_predicates(self):
        configured=os.environ.get("EXP0312_SOURCE")
        if not configured:
            self.skipTest("Set EXP0312_SOURCE to pinned native WGSL directory")
        src=Path(configured)
        original=checked(src/"tile-radiative-raster.wgsl")
        derived=generate(src)
        expr=re.compile(r"^\s*(?:accum_rgb|trans_rgb|accum_tau_v|overdraw)\s*[-+*/]?=.*;$",re.M)
        self.assertEqual(expr.findall(original),expr.findall(derived))
        for fragment in ("if (max_tr * peak_f_pix < 2.2e-5 && max_tr * peak_t_pix < 3.5e-4)",
                         "max_tr * max_flux_k * chord_emit > 2.5e-5",
                         "if (r2_px <= fq_s.w)", "if (q_perp <= q_max_k)"):
            self.assertEqual(original.count(fragment),derived.count(fragment))
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            tmp=Path(tmp)
            corrupt=original.replace("const CHUNK_SIZE: u32 = 64u;", "const CHUNK_SIZE: u32 = 32u;")
            (tmp/"tile-radiative-raster.wgsl").write_text(corrupt)
            with self.assertRaisesRegex(ValueError,"hash mismatch"):
                generate(tmp)


if __name__=="__main__":
    unittest.main()
