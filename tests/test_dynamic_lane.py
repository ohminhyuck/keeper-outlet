import math
import unittest
import dynamic_lane as dl


class TestDynamicLaneWrapper(unittest.TestCase):
    def test_exact_parity_with_original_evaluate(self):
        passer = (25.0, 4.0)
        receiver = (8.0, -1.0)
        opps_xy = [(18.0, 5.5), (30.0, 12.0), (14.0, -7.0)]
        opps_vel = [(-2.5, -3.0), (1.0, 0.5), (0.0, 2.0)]
        opps_pairs = list(zip(opps_xy, opps_vel))

        for name, sc in dl.SCENARIOS.items():
            orig = dl.evaluate(passer, receiver, opps_pairs, sc, samples=40)
            wrapped = dl.evaluate_pass_lane(passer, receiver, opps_xy, opps_vel, scenario=name)
            self.assertEqual(wrapped.within_range, orig['within_range'])
            self.assertEqual(wrapped.is_open, not orig['intercepted'])
            self.assertEqual(wrapped.lane_margin_s, orig['lane_margin_s'])
            self.assertEqual(wrapped.receiver_time_s, orig['keeper_time_s'])

    def test_static_vs_moving_opponent_flips_lane(self):
        passer = (24.0, 0.0)
        receiver = (8.0, 0.0)
        opp_xy = [(16.0, 3.8)]
        static_res = dl.evaluate_pass_lane(passer, receiver, opp_xy, [(0.0, 0.0)])
        moving_res = dl.evaluate_pass_lane(passer, receiver, opp_xy, [(0.0, -6.5)])
        self.assertTrue(static_res.is_open)
        self.assertFalse(moving_res.is_open)
        self.assertLess(moving_res.lane_margin_s, static_res.lane_margin_s)

    def test_left_right_reflection_invariance(self):
        passer = (26.5, 6.2)
        receiver = (10.0, -2.5)
        opps_xy = [(19.0, 3.0), (14.0, -4.5)]
        opps_vel = [(-3.0, -1.5), (2.0, 3.5)]

        orig = dl.evaluate_pass_lane(passer, receiver, opps_xy, opps_vel)
        flipped = dl.evaluate_pass_lane(
            (-passer[0], -passer[1]),
            (-receiver[0], -receiver[1]),
            [(-x, -y) for x, y in opps_xy],
            [(-vx, -vy) for vx, vy in opps_vel],
        )
        self.assertEqual(orig.is_open, flipped.is_open)
        self.assertEqual(orig.lane_margin_s, flipped.lane_margin_s)
        self.assertEqual(orig.receiver_time_s, flipped.receiver_time_s)
        self.assertAlmostEqual(orig.pass_distance_m, flipped.pass_distance_m, places=9)

    def test_boundary_and_degenerate_inputs(self):
        out_of_range = dl.evaluate_pass_lane((50.0, 0.0), (5.0, 0.0), [(25.0, 0.0)])
        self.assertFalse(out_of_range.within_range)
        self.assertIsNone(out_of_range.is_open)

        zero_len = dl.evaluate_pass_lane((10.0, 2.0), (10.0, 2.0), [(15.0, 2.0)])
        self.assertFalse(zero_len.within_range)
        self.assertIsNone(zero_len.is_open)

        no_opps = dl.evaluate_pass_lane((20.0, 0.0), (10.0, 0.0), [])
        self.assertTrue(no_opps.within_range)
        self.assertTrue(no_opps.is_open)
        self.assertTrue(math.isinf(no_opps.lane_margin_s))

    def test_zero_data_quickstart_example(self):
        res = dl.evaluate_pass_lane(
            passer_xy=(22.0, 5.0),
            receiver_xy=(8.0, 0.0),
            opp_xy=[(16.0, 8.0), (26.0, 4.0)],
            opp_vel=[(0.0, -4.0), (-2.0, 0.0)],
        )
        self.assertTrue(res.within_range)
        self.assertIsInstance(res.is_open, bool)
        self.assertIsInstance(res.lane_margin_s, float)


if __name__ == '__main__':
    unittest.main()


