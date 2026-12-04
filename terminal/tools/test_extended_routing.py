import tempfile
import unittest
from pathlib import Path
import struct
import numpy as np
import loop_routing_trace as rt
import tune_loop_cache as tuner

class ExtendedRouting(unittest.TestCase):
    def record(self, phase, layer, p, pos=0, rows=2):
        ids = [layer, layer+1]*rows
        return (rt.EXT_HEADER.pack(b'RTR1', phase, layer,p,0,pos,rows,2,512,3)
                + struct.pack(f'<{len(ids)}i', *ids)
                + struct.pack(f'<{len(ids)}f', *([0.5]*len(ids)))
                + struct.pack('<512i', *([-1]*512)))
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'c.verify.rtrace'
            data=b''.join(self.record(1,l,j) for l,j in rt.scheduled_visits(2))
            p.write_bytes(data)
            self.assertEqual(len(list(rt.extended_windows(p,2))[0]),64)
            self.assertEqual(len(tuner.sparse_trace(p,2)),1)
            self.assertEqual(next(rt.extended_records(p))['slots'][0],-1)
            p.write_bytes(data[:-1])
            with self.assertRaises(ValueError): list(rt.extended_windows(p,2))
            p.write_bytes(data)
            with self.assertRaises(ValueError): list(rt.extended_windows(p,3))
    def test_prefill(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'c.prefill.rtrace'
            data=b''.join(self.record(0,l,j,pos) for l,j in rt.scheduled_visits(2) for pos in (0,2))
            p.write_bytes(data)
            c,d,b=rt.prefill_counts(p,2)
            self.assertEqual(sum(c.values()),512)
            self.assertEqual(sum(d.values()),256)
            self.assertEqual(len(b),64)
            p.write_bytes(data+self.record(0,0,0))
            with self.assertRaises(ValueError): rt.prefill_counts(p,2)
    def test_ranking(self):
        base=np.arange(tuner.N,dtype=np.int32)
        t=[[(np.array([3,5]),np.array([4,1]),np.array([1,1]))]]
        r=tuner.ranked_candidates(base,t,[0,1],True,[{7:10}],1.0)
        self.assertEqual(r[0][0],7)
        np.testing.assert_array_equal(r[1],base)

if __name__=='__main__': unittest.main()
