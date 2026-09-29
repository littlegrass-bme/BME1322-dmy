import unittest
from run_external_benchmark import decode, prop, properties

class SgfParserTests(unittest.TestCase):
    def test_adjacent_properties_and_escaped_values(self):
        rec = r"(;EV[Test]PB[B2]PW[Pela79]C[hello\]world]RE[B+1]TE[Black win])"
        self.assertEqual(prop(rec, "PB"), "B2")
        self.assertEqual(prop(rec, "PW"), "Pela79")
        self.assertEqual(prop(rec, "C"), "hello]world")
        self.assertEqual(prop(rec, "RE"), "B+1")

    def test_decode_color_wdl_opening_and_plies(self):
        rec = "(;PB[B2]PW[Pela79]RE[W+1]TE[White win];B[dc]C[opening move];W[ee]C[opening move];B[ff]C[opening move];W[dg]C[opening move];B[fc]C[0ms];W[gc]C[12ms])"
        game = decode(rec, "B2", "Pela79", 1, "d3e5f6d7")
        self.assertEqual((game["ai_color"], game["outcome"], game["winner"]), ("black", "L", "white"))
        self.assertEqual(game["plies"], 6)
        self.assertEqual(game["ai_move_time_seconds"], 0.0)
        self.assertEqual(game["opponent_move_time_seconds"], 0.012)

if __name__ == "__main__": unittest.main()
