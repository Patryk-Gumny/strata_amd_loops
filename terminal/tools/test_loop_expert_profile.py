import tempfile, unittest, struct, pathlib
import loop_expert_profile as m
import loop_routing_trace as rt
from types import SimpleNamespace
class Test(unittest.TestCase):
    def test_build_select_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d); base=p/'base.bin'; adapter=p/'a.safetensors'; trace=p/'trace.bin'; adapter.write_bytes(b'test only')
            pairs=[(l,e) for l in range(48) for e in range(512)]; m.write_profile(base,pairs)
            with trace.open('wb') as f:
                for l in rt.schedule(2): f.write(struct.pack('<iiif',l,1,511,1.0))
            m.build(SimpleNamespace(base=base,adapter=adapter,trace=[trace],passes=2,out=None,confirm_all_passes=True))
            candidate=m.sidecar(adapter,2); self.assertEqual(m.read_profile(candidate)[0],(16,511))
            args=['--loop-adapter',str(adapter)]; self.assertEqual(m.select(args)[-2:],['--expert-profile',str(candidate)])
            for v in [[],args+['--loop-passes','1'],args+['--expert-profile',str(base)]]: self.assertEqual(m.select(v),v)
            counts,_=m.trace_counts([trace]); self.assertEqual(sum(counts.values()),64)
            self.assertEqual(sum(counts[x] for x in m.read_profile(candidate)[:48]),64)
            trace.write_bytes(trace.read_bytes()[:-1]); self.assertRaises(ValueError,m.trace_counts,[trace])
    def test_schedule_and_mixed_passes(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'trace'
            def write(schedule,width):
                with p.open('wb') as f:
                    for l in schedule:
                        for _ in range(width): f.write(struct.pack('<iiif',l,1,1,1.0))
            for t in (1,2,3,8):
                write(rt.schedule(t),3)
                w=list(rt.windows(p,t)); self.assertEqual(len(w),1)
                self.assertEqual(len(w[0]),48+16*(t-1))
                c,r=m.trace_counts([p],t)
                self.assertEqual(sum(c.values()),3*(48+16*(t-1)))
                if t!=2: self.assertRaises(ValueError,list,rt.windows(p,2))
            write(rt.schedule(2)[:-1],1)
            self.assertRaises(ValueError,list,rt.windows(p,2))
    def test_weighted_mix(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d); base=p/'base'; ad=p/'a'; ad.write_bytes(b'a')
            m.write_profile(base,[(l,e) for l in range(48) for e in range(512)])
            paths=[]
            for expert,width in ((4,10),(5,1)):
                q=p/str(expert); paths.append(q)
                with q.open('wb') as f:
                    for l in rt.schedule(2):
                        for _ in range(width): f.write(struct.pack('<iiif',l,1,expert,1.0))
            out=p/'candidate'; m.build(SimpleNamespace(base=base,adapter=ad,trace=paths,passes=2,out=out,confirm_all_passes=True,weights=[1,2]))
            self.assertEqual(m.read_profile(out)[0],(16,5))
            self.assertEqual(len(m.read_profile(out)),24576)
if __name__=='__main__': unittest.main()
