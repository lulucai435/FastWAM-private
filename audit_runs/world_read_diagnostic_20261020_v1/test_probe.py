import unittest
import torch
import torch.nn.functional as F
from attention_probe import decompose, heads, tokens, replacement, perturb_native, temporal_metrics


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.q = torch.randn(2, 3, 12, dtype=torch.float64)
        self.kv, self.vv = [torch.randn(2, 7, 12, dtype=torch.float64) for _ in range(2)]
        self.ka, self.va = [torch.randn(2, 3, 12, dtype=torch.float64) for _ in range(2)]

    def probe(self, mask=None):
        return decompose(self.q, self.kv, self.vv, self.ka, self.va, 3, mask)

    def reference(self, mask=None):
        return F.scaled_dot_product_attention(heads(self.q,3),
            heads(torch.cat([self.kv,self.ka],1),3),
            heads(torch.cat([self.vv,self.va],1),3),attn_mask=mask)

    def test_exact_joint_and_mask(self):
        for mask in (None, torch.rand(3,10)>.3,
                     torch.randn(2,1,3,10,dtype=torch.float64)):
            torch.testing.assert_close(self.probe(mask)["joint"], self.reference(mask),
                                       atol=1e-12, rtol=1e-12)

    def test_empty_branch_and_empty_row(self):
        mask=torch.ones(3,10,dtype=torch.bool)
        mask[0,:7]=False
        mask[1,7:]=False
        mask[2,:]=False
        p=self.probe(mask)
        self.assertTrue(torch.isfinite(p["joint"]).all())
        torch.testing.assert_close(p["joint"],self.reference(mask),atol=1e-12,rtol=1e-12)
        self.assertTrue((p["alpha"][:,:,0]==0).all())
        self.assertTrue((p["alpha"][:,:,1]==1).all())

    def test_partition_reuse_is_mixed_partition(self):
        old=self.probe()
        self.q=self.q+.3
        now=self.probe()
        result=replacement(now,old,"video_partition")
        alpha=torch.sigmoid(old["video_logz"]-now["action_logz"])
        torch.testing.assert_close(result,alpha*old["video"]+(1-alpha)*now["action"])
        self.assertGreater(float((result-now["joint"]).abs().max()),1e-5)

    def test_noop_preserves_native_bfloat16(self):
        p=self.probe()
        native=tokens(self.reference()).to(torch.bfloat16)
        for mode in ("video_fresh_alpha","video_partition","action_fresh_alpha","attention"):
            self.assertTrue(torch.equal(perturb_native(native,p,p,mode),native))

    def test_fresh_alpha_action_preserved(self):
        old=self.probe()
        self.q=self.q+.5
        now=self.probe()
        torch.testing.assert_close(replacement(now,old,"video_fresh_alpha")-now["joint"],
                                   now["alpha"]*(old["video"]-now["video"]))

    def test_target_normalized_metrics(self):
        x=torch.tensor([[[1.,0.]],[[2.,0.]],[[0.,0.]]])
        m=temporal_metrics(x)
        self.assertAlmostEqual(float(m["relative_l2"][0,0,1]),.5)
        self.assertAlmostEqual(float(m["relative_l2"][0,1,0]),1.)
        self.assertEqual(float(m["cosine"][0,2,2]),1.)


if __name__ == "__main__":
    unittest.main()
