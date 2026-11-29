import unittest
import numpy as np
from scripts.factor_interaction_discovery import discover,make_demo,split_indices,permute_within_groups
from scripts.sobol_interaction_benchmark import response,sobol_indices
from scripts.quantization_pairwise_design import generate_design,analyse_design

class FactorInteractionTests(unittest.TestCase):
    def test_permutation_preserves_group_membership(self):
        values=np.arange(12,dtype=float); groups=np.repeat([0,1,2],4)
        shuffled=permute_within_groups(values,groups,np.random.default_rng(4))
        for group in np.unique(groups):
            ix=np.flatnonzero(groups==group)
            self.assertEqual(sorted(shuffled[ix].tolist()),values[ix].tolist())
    def test_invalid_permutation_count_rejected(self):
        x,y,g=make_demo(seed=2,n=100)
        with self.assertRaises(ValueError): discover(x,y,[f"x{i}" for i in range(5)],g,permutations=0)
    def test_group_split_has_no_leakage(self):
        groups=np.repeat(np.arange(20),5); tr,te=split_indices(len(groups),groups,seed=5)
        self.assertFalse(set(groups[tr]) & set(groups[te]))
    def test_known_pair_interaction_is_screened(self):
        x,y,g=make_demo(seed=7,n=1600); r=discover(x,y,[f"x{i}" for i in range(5)],g,seed=7,permutations=99,bootstrap=100)
        found=next(p for p in r["pair_results"] if (p["factor_a"],p["factor_b"])==("x0","x1"))
        self.assertGreater(found["train_partial_sse_reduction"],0); self.assertEqual(r["split"],"group_holdout")
    def test_constant_factor_has_undefined_rank_correlation(self):
        rng=np.random.default_rng(1); z=rng.normal(size=100); x=np.column_stack([z,np.ones(100),np.arange(100)])
        y=2*z+rng.normal(size=100); r=discover(x,y,["a","b","c"],seed=2,permutations=9,bootstrap=10)
        pair=next(p for p in r["pair_results"] if p["factor_a"]=="a" and p["factor_b"]=="b")
        self.assertIsNone(pair["spearman"])

class SobolTests(unittest.TestCase):
    def test_pair_and_triple_interactions_detected(self):
        r=sobol_indices(lambda x:response(x,"pair_triple"),4,n=30000,seed=3,max_order=3)
        pair={tuple(v["subset"]):v["pure_index"] for v in r["interactions"] if v["order"]==2}
        triple={tuple(v["subset"]):v["pure_index"] for v in r["interactions"] if v["order"]==3}
        self.assertGreater(pair[(0,1)],.20); self.assertGreater(triple[(1,2,3)],.05)
        self.assertGreater(r["total_order"][0],r["first_order"][0])
    def test_additive_model_has_small_interactions(self):
        r=sobol_indices(lambda x:response(x,"additive"),4,n=12000,seed=4,max_order=3)
        self.assertTrue(all(abs(v["pure_index"])<.08 for v in r["interactions"]))
    def test_zero_variance_is_flagged(self):
        self.assertIn("warning",sobol_indices(lambda x:response(x,"null"),3,n=100,seed=1))
    def test_invalid_sample_count_rejected(self):
        with self.assertRaises(ValueError): sobol_indices(lambda x:response(x,"additive"),3,n=1)
    def test_pair_triple_requires_four_factors(self):
        with self.assertRaises(ValueError): response(np.zeros((10,3)),"pair_triple")

class QuantizationPairTests(unittest.TestCase):
    def test_factorial_design_and_interaction(self):
        rows=generate_design(["L0","L1"],4,2,[0,1,2],seed=9); self.assertEqual(len(rows),12)
        for row in rows:
            a,b=int(row["a_level"]),int(row["b_level"]); row["metric"]=str(2*a+3*b+5*a*b+.01*int(row["replicate"]))
        r=analyse_design(rows,bootstrap=100,seed=2)
        self.assertEqual(r["pair_count"],1); self.assertAlmostEqual(r["results"][0]["interaction_mean"],5.,places=8)
    def test_incomplete_factorial_block_rejected(self):
        rows=generate_design(["L0","L1"],seeds=[0])
        with self.assertRaises(ValueError): analyse_design(rows[:-1])
    def test_empty_seed_list_rejected(self):
        with self.assertRaises(ValueError): generate_design(["L0","L1"],seeds=[])
    def test_single_replicate_has_no_bootstrap_ci(self):
        rows=generate_design(["L0","L1"],seeds=[0])
        for row in rows:
            a,b=int(row["a_level"]),int(row["b_level"]); row["metric"]=str(a*b)
        result=analyse_design(rows)
        self.assertIsNone(result["results"][0]["bootstrap_ci95"])

if __name__=="__main__": unittest.main()
