import itertools
import unittest

from admission import Record, Tile, budgets, commit, cull_word, eligible, pcg, stage_only

def fixture(slots=range(5)):
    return tuple(Record(slot,100+slot,1 if slot<=2 else 2) for slot in slots)

class Admission(unittest.TestCase):
    def test_live_seed_rank_can_change_eligibility(self):
        # Two raw multi-tile records and one possible retained slot.
        slot,seed=0,3
        live=Record(slot,cull_word(33,slot,2,seed),1)
        clean=Record(slot,cull_word(33,slot,0,seed),1)
        self.assertEqual((live.rank,clean.rank),(63164,12258))
        self.assertEqual(eligible([live],1,(2,0)),())
        self.assertEqual(eligible([clean],1,(2,0)),(clean,))
        self.assertEqual(live.depth,33)
        self.assertNotEqual(live.bounds_z & 0x7fffffff,33)

    def test_atomic_overflow_has_no_unique_stock_class_count(self):
        records=fixture()
        self.assertEqual(eligible(records,3,(3,2)),records)
        stock_classes={sum(r.priority==2 for r in arrivals[:3]) for arrivals in itertools.permutations(records)}
        self.assertEqual(stock_classes,{0,1,2})
        self.assertEqual(budgets(3,3,2),(2,1))

    def test_pressure_selection_independent_of_all_arrival_permutations(self):
        outcomes=set()
        for records in itertools.permutations(fixture()):
            tile=Tile(3,1,5,(3,2),records)
            outcomes.add(stage_only([tile],5,10,4038))
        self.assertEqual(len(outcomes),1)
        status,spans=outcomes.pop()
        self.assertEqual(status,"ready")
        self.assertEqual(spans,((1,(52428800,52953089,53477378)),))

    def test_no_pressure_and_all_budget_exhaustion_leave_identical_stock(self):
        stock=tuple(range(11))
        a=Tile(3,1,5,(3,2),fixture())
        b=Tile(3,6,5,(3,2),fixture())
        for mode in [stage_only([Tile(5,0,5,(3,2),fixture())],11,10,4038),
                     stage_only([a,b],11,10,4038,tile_cap=1),
                     stage_only([a,b],11,10,4038,record_cap=9),
                     stage_only([a,b],11,10,4038,staged_cap=5)]:
            self.assertIn(mode[0], ("no-pressure","capacity"))
            self.assertIs(commit(stock,mode),stock)

    def test_late_invalid_tile_cannot_expose_first_staged_tile(self):
        stock=tuple(range(11))
        good=Tile(3,1,5,(3,2),fixture())
        duplicate=Tile(3,6,5,(3,2),fixture([0,0,2,3,4]))
        missing=Tile(3,6,5,(3,2),fixture([0,2,3,4]))
        overlapping=Tile(3,3,5,(3,2),fixture())
        unused_neighbor=Tile(2,3,0,(0,0),())
        for bad in (duplicate,missing,overlapping,unused_neighbor):
            plan=stage_only([good,bad],11,10,4038)
            self.assertEqual(plan,("invalid",()))
            self.assertIs(commit(stock,plan),stock)

    def test_no_key_collisions_at_physical_slot_limit(self):
        size=1<<19
        self.assertEqual(len({pcg(slot ^ 4038 ^ 0x9e3779b9) for slot in range(size)}),size)

if __name__=="__main__":
    unittest.main()
