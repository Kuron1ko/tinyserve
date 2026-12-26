import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mixed_slo import score, summarize_seeds


class RequestSLOTests(unittest.TestCase):
    def test_worst_gap_includes_first_to_second_and_failures_are_misses(self):
        rows = [
            {"prompt_tokens":80,"ok":True,"token_times_s":[.0625,.1875,.203125]},
            {"prompt_tokens":72,"ok":False,"token_times_s":[.01]},
            {"prompt_tokens":900,"ok":True,"token_times_s":[.25]},
        ]
        s = score(rows,(100,250,100),rate=3,elapsed=2,short_max_tokens=80)
        self.assertEqual(s["all"]["succeeded"],2)
        self.assertEqual(s["all"]["met"],1)
        self.assertEqual(s["short"]["attainment"],0)
        self.assertEqual(s["long"]["attainment"],1)
        self.assertEqual(s["all"]["goodput_fixed_window_rps"],1)
        self.assertEqual(s["all"]["goodput_wall_rps"],.5)
        self.assertEqual(score(rows,(100,250,125),3,2,short_max_tokens=80)["all"]["met"],2)
        self.assertEqual(score(rows,(100,250,125),3,2,short_max_tokens=900)["all"]["met"],1)

    def test_three_seed_median_does_not_pool_successful_requests(self):
        one = lambda times: score([dict(prompt_tokens=200,ok=True,token_times_s=[x]) for x in times],
                                  (200,500,100),rate=2,elapsed=1,short_max_tokens=200)
        result = summarize_seeds([{"groups":one(times)} for times in ([.1,.1],[.5,.5],[.1,.1])])
        self.assertEqual(result["all"]["met"],4)
        self.assertEqual(result["all"]["attainment_median"],1)
        self.assertIsNone(result["long"]["attainment_median"])


if __name__ == "__main__":
    unittest.main()
