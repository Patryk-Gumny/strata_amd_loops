import tempfile
import unittest
from pathlib import Path
import struct
import numpy as np
import tune_loop_cache as m
import loop_routing_trace as rt
from replay_cache_policy import Policy, simulate

class TestTune(unittest.TestCase):
    def fixture(self, path, seed):
        rng=np.random.default_rng(seed)
        with path.open('wb') as f:
            for w in range(5):
                for l in rt.schedule(2):
                    for row in range(1+w%3):
                        ids=rng.choice(512,10,replace=False)
                        f.write(struct.pack('<ii10i10f',l,10,*ids,*([.1]*10)))

    def test_sparse_matches_old_replay(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.trace';self.fixture(p,7)
            windows=[[(l,np.asarray(rows,dtype=np.int32)) for l,rows in w] for w in rt.windows(p,2)]
            trace=m.sparse_trace(p,2)
            rng=np.random.default_rng(42); rank=rng.permutation(m.N)
            for slots in (100,7593,m.N):
                for pol in (Policy(every=4),Policy(every=2,swaps=48),Policy(every=10**9)):
                    r=m.replay(trace,rank,slots,pol)
                    initial=np.column_stack((rank[:slots]//m.NE,rank[:slots]%m.NE))
                    old=simulate(windows,initial,pol)
                    self.assertEqual((r['lookups'],r['misses'],r['distinct_misses'],r['swaps']),
                                     (old['entries'],old['miss_ent'],old['miss_dist'],old['swaps']))

    def test_rank_permutation_and_endpoints(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.trace';self.fixture(p,8)
            trace=m.sparse_trace(p,2);base=np.random.default_rng(4).permutation(m.N)
            ranks=m.ranked_candidates(base,[trace],[0,.25,.5,.75,1])
            self.assertTrue(np.array_equal(ranks[1],base))
            count=np.zeros(m.N)
            for ix,c,_ in trace: count[ix]+=c
            self.assertTrue(np.all(count[ranks[0]][:-1]>=count[ranks[0]][1:]))
            for rank in ranks.values():self.assertTrue(np.array_equal(np.sort(rank),np.arange(m.N)))

    def test_duplicate_and_policy_guards(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.trace';self.fixture(p,9)
            q=Path(d)/'b.trace';q.write_bytes(p.read_bytes())
            with self.assertRaises(ValueError):m.partitions([p],[q],[p],2)
        for bad in ('1,193,.7,1.5','-1,96,.7,1.5','4,96,nan,1.5','4,96,.7,-1','not a policy'):
            with self.assertRaises(ValueError):m.policy_from(bad)
        self.assertEqual(m.policy_from('4,96,.7,1.5').swaps,96)

    def test_repeated_core_distinct_visits(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.trace'
            with p.open('wb') as f:
                for l in rt.schedule(2):
                    for _ in range(3): f.write(struct.pack('<iiif',l,1,7,1.0))
            trace=m.sparse_trace(p,2)
            ix,c,dc=trace[0]
            self.assertEqual(int(c.sum()),64*3)
            self.assertEqual(int(dc.sum()),64)
            j=np.where(ix==16*512+7)[0][0]
            self.assertEqual((c[j],dc[j]),(6,2))

    def test_payload_diagnostics_and_ranking(self):
        trace = [(np.array([0,512]), np.array([3,2]), np.array([1,1]))]
        rank = np.arange(m.N)
        sizes = [10,100]+[10]*(m.NL-2)
        r = m.replay(trace,rank,1,Policy(every=0),sizes)
        self.assertEqual(r['missed_payload_bytes'],100)
        self.assertEqual(sum(r['distinct_misses_by_layer']),1)
        self.assertEqual(r['refill_payload_bytes'],0)
        weighted = m.ranked_candidates(rank,[trace],[0],True,layer_bytes=sizes)
        self.assertEqual(int(weighted[0][0]),512)

if __name__=='__main__':unittest.main()
