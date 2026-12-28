"""The fixes after the third audit of the reasoning labels (27 December): plans of long episodes, ticks, an arm at its starting pose, end steps on the way back, cables, and a source left out."""
import collections
import copy
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import reason_ask as Q
import reason_cloth as C
import reason_ends as E
import reason_modal
import reason_more as M
import reason_repair as rr
import reason_sensors as R
import reason_v2 as V
from test_reason_ask import words, with_wrist, yam_store
from test_reason_v2 import args, fake_reply, make_store


def rows(n):
    return [dict(step_id=f"e1f{4 * k:02d}", frame=4 * k, is_task=k % 2 == 0, gripper="open", instruction="put the cup in the bin", instructions=[], rate=5.0) for k in range(n)]


def test_plan_length():
    """Five steps as before for a short episode and for the plain request, more for a long one."""
    assert [V.plan_most(rows(n)) for n in (5, 14, 15, 29, 30, 90)] == [5, 5, 8, 8, 10, 10]
    ask = V.ask_for("yam_bimanual")
    assert V.expect_for(rows(40), ask)["plan_range"] == [1, 10] and V.expect_for(rows(40))["plan_range"] == [1, 5]
    for robot in ("so100", "yam_bimanual", "franka_droid"):
        new, old = V.system_prompt(robot, V.ask_for(robot)), V.system_prompt(robot)
        assert V.PLAN_RULE in new and V.WHOLE_RULE in new and "five steps" not in new and "o five steps" in old and V.PLAN_RULE not in old
        assert (V.START_RULE in new) == (robot != "franka_droid")


def test_tool_is_a_step():
    e = dict(parts=1, plan_range=[1, 8])
    merge = lambda *plan: [x for x in V.v2_errors(dict(plan=list(plan), task_steps=[]), e) if "merge them" in x]
    assert merge("take the tongs", "put the bread on the plate with the tongs") == [] and merge("pick up the bread", "put the bread on the plate with the tongs")


def chain(plan, *steps):
    names = sorted({n for _, x in steps for n in x})
    return dict(plan=plan, objects=names, task_steps=[dict(id=f"e1f{8 * k:02d}", memory=dict(done=d, objects=[dict(name=n, state=s) for n, s in x.items()])) for k, (d, x) in enumerate(steps)])


def test_ticks():
    two = ["place the clear bottle and green bottle in the bag"]
    table, held, there = "on the table", "held above the table", "in the bag"
    at = lambda y: [x.split()[0] for x in V.tick_errors(y)]
    assert at(chain(two, ([False], {"clear bottle": table, "green bottle": table}), ([True], {"clear bottle": held}))) == ["e1f08"]              # yam_abc 25851
    assert at(chain(two, ([False], {"clear bottle": table, "green bottle": table}), ([True], {"clear bottle": there, "green bottle": table}))) == ["e1f08"]
    assert at(chain(two, ([False], {"clear bottle": table, "green bottle": table}), ([False], {"clear bottle": there}), ([True], {"green bottle": there}))) == []
    one = ["put the small white bottle in the bag", "put the white bottle in the bag"]
    assert at(chain(one, ([False] * 2, {"small white bottle": table, "white bottle": table}), ([True, False], {"small white bottle": there, "white bottle": held}))) == []
    assert at(chain(one[1:], ([False], {"white bottle": table}), ([True], {"white bottle": held}))) == ["e1f08"]
    assert at(chain(["pick up the cup"], ([False], {"cup": table}), ([True], {"cup": held}))) == []                                                # held is its goal
    assert at(chain(["put the cup on the plate"], ([False], {"cup": table, "plate": table}), ([True], {"cup": "on the plate", "plate": table}))) == []
    y = chain(one[1:], ([False], {"white bottle": table}), ([True], {"white bottle": held}))
    assert any("not in its place" in x for x in V.v2_errors(y, dict(ticks=True))) and not any("not in its place" in x for x in V.v2_errors(y, {}))


TABLE, HELD_UP = "on the table", "held above the table"


@pytest.mark.parametrize("plan, start, then", (
    ("place the pepsi can near the brown chip bag", {"pepsi can": TABLE, "brown chip bag": TABLE}, {"pepsi can": "near the brown chip bag", "brown chip bag": TABLE}),
    ("place the cup between the plate and the bowl", {"cup": TABLE, "plate": TABLE, "bowl": TABLE}, {"cup": "between the plate and the bowl", "plate": TABLE, "bowl": TABLE}),
    ("put the spoon from the cup into the bowl", {"spoon": "in the cup", "cup": TABLE}, {"spoon": "in the bowl", "cup": TABLE}),
    ("place the lid of the jar on the table", {"lid": "on the jar", "jar": TABLE}, {"lid": TABLE, "jar": TABLE}),
    (["put the first piece of bread on the plate", "put the second piece of bread on the plate"], {"bread": "in the basket"}, {"bread": "one on the plate, one held in the tongs"}),
    (["put the first piece of bread on the plate", "put the second piece on the plate"], {"bread": "in the basket"}, {"bread": "one on the plate, one held in the tongs"}),
    (["put the cup on the plate", "move the cup to the shelf"], {"cup": TABLE}, {"cup": "held above the plate"}),
    ("put the cup and spoon on the table", {"cup": TABLE, "spoon": TABLE}, {"cup": TABLE, "spoon": TABLE}),
    ("put the cup and spoon in the bin", {"cup": TABLE}, {"cup": "in the bin", "spoon": "under the lid"}),                                  # the spoon is first named at the tick
    ("put the pen in the holder", {"pen": TABLE}, {"pen": "held upright in the holder"}),
    ("move the cup off the plate", {"cup": "on the plate"}, {"cup": "held above the plate"}),
    ("put the clear and green bottles in the bag", {"clear bottle": TABLE, "green bottle": TABLE}, {"clear bottle": "in the bag", "green bottle": "in the bag"})))
def test_right_ticks_stay(plan, start, then):
    plan = [plan] if isinstance(plan, str) else plan
    assert V.tick_errors(chain(plan, ([False] * len(plan), start), ([True] + [False] * (len(plan) - 1), then))) == []


def test_tick_goes_by_its_own_memory():
    """A memory lists up to six things. A cup last named while it was held, then left out, is not held for ever; and a state that changed and came back did change."""
    assert V.tick_errors(chain(["put the cup in the bin"], ([False], {"cup": TABLE}), ([False], {"cup": "held by the gripper"}), ([True], {"spoon": TABLE}))) == []
    turned = ["put the cup and spoon in the bin"], ([False], {"cup": TABLE, "spoon": TABLE}), ([False], {"cup": HELD_UP, "spoon": TABLE}), ([False], {"spoon": HELD_UP}), ([True], {"cup": TABLE, "spoon": "in the bin"})
    assert V.tick_errors(chain(*turned)) == []


@pytest.mark.parametrize("plan, start, then", (
    ("move the cup and spoon to the bin", {"cup": TABLE, "spoon": TABLE}, {"cup": "in the bin", "spoon": TABLE}),
    ("put the clear and green bottles in the bag", {"clear bottle": TABLE, "green bottle": TABLE}, {"clear bottle": "in the bag", "green bottle": TABLE}),
    ("put the clear and green bottles in the bag", {"clear bottle": TABLE, "green bottle": TABLE}, {"clear bottle": "held in the right gripper", "green bottle": TABLE}),
    ("pick up the cup and spoon and place them in the bin", {"cup": TABLE, "spoon": TABLE}, {"cup": "in the bin", "spoon": TABLE}),
    ("put the cup, the fork and the spoon in the bin", {"cup": TABLE, "fork": TABLE, "spoon": TABLE}, {"cup": "in the bin", "fork": "in the bin", "spoon": TABLE}),
    ("place the cup and spoon near the plate", {"cup": TABLE, "spoon": TABLE}, {"cup": "near the plate", "spoon": TABLE}),
    ("place the cup near the plate", {"cup": TABLE, "plate": TABLE}, {"cup": "held near the plate", "plate": TABLE}),
    ("put the cup in the bin", {"cup": TABLE}, {"cup": "held in the left gripper over the bin"}),
    ("put the bread on the plate with the tongs", {"bread": TABLE}, {"bread": "held in the air by the tongs"})))
def test_early_ticks_go_back(plan, start, then):
    assert len(V.tick_errors(chain([plan], ([False], start), ([True], then)))) == 1


# The ten "move X near Y" plans of the fourth audit's Fractal chains: the first memory, and the one that ticks them. With "place", the first check rejected eight.
NEAR_PLANS = (
    ("move rxbar blueberry near 7up can", {"rxbar blueberry": "on the counter", "7up can": "upright on the counter"},
     {"rxbar blueberry": "on the counter near the 7up can", "7up can": "upright on the counter"}),
    ("move pepsi can near brown chip bag", {"pepsi can": "upright on the counter", "brown chip bag": "lying on the counter"},
     {"pepsi can": "on counter near brown chip bag", "brown chip bag": "lying on the counter"}),
    ("move the green jalapeno chip bag near the pepsi can", {"green jalapeno chip bag": "on the counter, far", "pepsi can": "on the counter, left"},
     {"green jalapeno chip bag": "on the counter near pepsi can", "pepsi can": "on the counter, left"}),
    ("move the apple near the 7up can", {"apple": "on the counter", "7up can": "upright on the counter"},
     {"apple": "next to the 7up can", "7up can": "upright on the counter"}),
    ("move the green rice chip bag near the brown chip bag", {"green rice chip bag": "on the far side of the counter", "brown chip bag": "on the near side of the counter"},
     {"green rice chip bag": "on the counter near the brown chip bag", "brown chip bag": "on the near side of the counter"}),
    ("move green can near rxbar blueberry", {"green can": "on the counter", "rxbar blueberry": "on the counter, left of the can", "white bowl": "on the counter, behind the can", "drawer": "open"},
     {"green can": "on the counter, next to the rxbar blueberry", "rxbar blueberry": "on the counter", "white bowl": "on the counter", "drawer": "open"}),
    ("move green rice chip bag near blue chip bag", {"green rice chip bag": "on the counter", "blue chip bag": "on the counter, to the right"},
     {"green rice chip bag": "on the counter, next to blue bag", "blue chip bag": "on the counter"}),
    ("move coke can near green jalapeno chip bag", {"coke can": "upright on the counter", "green jalapeno chip bag": "flat on the counter"},
     {"coke can": "upright next to the bag", "green jalapeno chip bag": "flat on the counter"}),
    ("move the blue chip bag near the redbull can", {"blue chip bag": "on the counter", "redbull can": "standing far back", "sponge": "on the counter"},
     {"blue chip bag": "on the counter near redbull can", "redbull can": "standing far back", "sponge": "on the counter"}),
    ("move pepsi can near green jalapeno chip bag", {"pepsi can": "upright at back right", "green jalapeno chip bag": "flat in front center"},
     {"pepsi can": "beside the bag", "green jalapeno chip bag": "flat in front center"}),
)


@pytest.mark.parametrize("plan, start, then", NEAR_PLANS)
@pytest.mark.parametrize("verb", ("move", "place"))
def test_real_plans_near_a_thing(verb, plan, start, then):
    plan = plan.replace("move", verb, 1)
    assert V.tick_errors(chain([plan], ([False], start), ([True], then))) == []
    thing = max((n for n in start if n in plan.split(" near ")[0]), key=len)
    assert len(V.tick_errors(chain([plan], ([False], start), ([True], dict(then, **{thing: "held above the counter"}))))) == 1


def reach(eef=False):
    """An arm that rests for 20 rows, goes to a thing 60 degrees (or 0.6 m) aside by row 30 and shuts there at row 32."""
    S = np.zeros((40, 7))
    S[20:30, 0], S[30:, 0] = np.linspace(0, 60, 10), 60
    return S / 100 if eef else S


@pytest.mark.parametrize("eef", (False, True))
def test_at_start(eef):
    S, kind = reach(eef), "eef" if eef else "joint"
    assert [R.at_start(S, kind, 32, r) for r in (0, 8, 19, 28, 35)] == ["aside"] * 3 + [None] * 2
    assert R.at_start(S, kind, None, 8) == "still" == R.at_start(S * .1, kind, 32, 8) and R.at_start(S, kind, 10, 8) == "still"      # it never shuts; what it takes is here
    assert [R.at_start(S, kind, 32, r, full=10) for r in (0, 8, 19)] == ["still", "still", "aside"]                                    # until row 10 it has a thing in its jaws
    down = np.zeros_like(S)
    down[:, 2] = S[:, 0]
    assert R.at_start(down, kind, 32, 8) == "far"                                                                                    # straight below or ahead
    near = S * .3
    assert not eef or R.at_start(near, kind, 32, 8) == "far" and R.at_start(near, kind, 32, 8, True) == "still"                      # 18 cm: a robot that drives may be there


def test_reached_early():
    says = lambda x, first=False, **arms: R.reached_early(x, arms or {"": "aside"}, first) is not None
    for x in ("Reached the blue marker.", "lego block: on the table, between the open fingers", "The open {gripper} surrounds the {cup}.", "The closed {gripper} is above the {tape}, so the reach worked.",
              "The open gripper hovers above the lid;"):
        assert says(x), x
    for x in ("The open {gripper} moves toward the {cup}.", "The {gripper} has not reached the {cup} yet.", "The gripper is high above the cup.", "The gripper is above the table.", "Reach the cup.",
              "The gripper is near the cup.", "Close the gripper once the cup is reached.", "The {cup} stands above the {plate}."):
        assert not says(x), x
    assert not says("The open gripper is above the cup.", True) and says("The open gripper is just above the cup.", True) and says("Reached the cup.", True)        # "above" at the start is only higher up
    assert not R.reached_early("The gripper is above the cup.", {"": "far"}, False) and R.reached_early("Reached the cup.", {"": "far"}, False)
    assert not says("Reached the cup.", left="aside", right=None) and says("Reached the cup.", left="aside", right="still")           # molmoact 2058: the other arm did
    assert says("The {left gripper} is above the cup.", left="aside", right=None) and not says("The {right gripper} is above the cup.", left="aside", right=None)


def test_true_sentences_at_the_start():
    says = lambda x, shut=(), **arms: R.reached_early(x, arms or {"": "aside"}, False, shut) is not None
    for x in ("Nothing is between the open fingers.", "No object has been reached.", "No block is between the fingers.", "The gripper is open, without anything between the fingers."):
        assert not says(x), x
    assert says("The open gripper is above the basket, no contact.")                                         # droid 25925: "no" says nothing of where it is
    pen = "pen: held between the fingers"
    assert says(pen) and not says(pen, [""]) and says("Reached the pen.", [""])                            # jaws shut from the start may have it
    assert not says("The pen is between the left fingers.", ["left"], left="aside", right="aside") and says("The pen is between the right fingers.", ["left"], left="aside", right="aside")


def test_full_and_shut_jaws_at_the_start():
    pan, told = [0] * 24, [0.0] * 10 + [1.0] * 14
    for o, last, full, shut in ((.4, .4, 10, 10), (.03, .4, 0, 0), (.03, 1.0, 0, 10), (1.0, .4, 0, 0)):            # .03 before a grasp: surely empty
        j, _ = jaws([o] * 10 + [1.0] * 10 + [last] * 4, (told if o < 1 else [1.0] * 24)[:20] + [float(last == 1)] * 4, pan)
        assert (R.full_until(j), R.shut_until(j)) == (full, shut), o


def test_early_reach_drops_one_step():
    """It takes the step, never the whole episode, however many there are; and no memory after it."""
    x = lambda f, col="think": dict(episode=3, frame=f, column=col, kind=R.EARLY, jaws="", sentence=f"S{f}.", task=True)
    steps = {3: {f: f"T{f}." for f in range(0, 64, 8)}}
    got = R.drop_list([x(8), x(16, "memory_out")], steps)
    assert {f: v["kind"] for f, v in got["3"].items()} == {"8": R.EARLY, "16": R.EARLY} and R.drop_list([dict(x(8), task=False)], steps) == {}


def moved_store(root, name="so100_x", robot="so100"):
    """make_store's episodes of a SO-100 arm that rests at first, goes 60 degrees aside, shuts on a thing, lets go of it, goes back and shuts on nothing."""
    d = make_store(root, name, robot)
    with_wrist(d)
    t = pq.read_table(d / "data/shard-0000.parquet").to_pylist()
    n = max(r["row"] for r in t if r["episode"] == 0) + 1
    pan = np.interp(np.arange(n), [0, 8, 12, 22, 26], [0, 0, 60, 60, 0])
    k = np.arange(n)
    wide = np.select([(k >= 14) & (k < 19), k >= 24], [.4, .0], 1.0)
    told = np.select([(k >= 13) & (k < 18), k >= 23], [.0, .0], 1.0)
    unit = 1.0
    for r in t:
        if r["episode"] == 0:
            r["state"] = [float(pan[r["row"]]), *r["state"][1:6], unit * float(wide[r["row"]])]
            r["action"] = [*r["action"][:6], unit * float(told[r["row"]])]
    pq.write_table(pa.Table.from_pylist(t), d / "data/shard-0000.parquet")
    V.cmd_chains(args(root, source=name))
    return d, n


def test_request_says_it(tmp_path):
    _, n = moved_store(tmp_path)
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    c = "so100_x-0"
    got = {r["frame"]: r for r in run.by_chain[c]}
    assert {f for f, r in got.items() if r["at_start"] == "arm"} == {f for f in got if f <= 8}
    text = words(V.build_messages(c, run.by_chain[c], run.frames, run.system, run.wrist))
    assert text.count("- arm: still at its starting pose") == len([f for f in got if f <= 8]) and f"Plan: at most {V.plan_most(run.by_chain[c])} steps" in text
    assert {f for f, r in got.items() if r["back"]} == {f for f in got if f >= 26} != set()                       # shut again at 24, home at 26
    plain = V.SourceRun(tmp_path, "so100_x", "p", None, ask="plain")
    assert "starting pose" not in words(V.build_messages(c, plain.by_chain[c], plain.frames, plain.system, plain.wrist))


def test_check_flags_it(tmp_path):
    """reason_sensors.check on a label file: the reach that has not begun, in one step."""
    moved_store(tmp_path)
    run = V.SourceRun(tmp_path, "so100_x", "s", None)
    e = run.expects["so100_x-0"]
    y = fake_reply(e["task_ids"], e["motion_ids"])
    i = next(s for s in y["task_steps"] if s["id"] == "e1f08")
    i["memory"]["event"] = "Lay still."
    for s in y["task_steps"][1:]:                                    # it stays in the memory, where it is right later on
        s["memory"]["objects"][0]["state"] = "on the table, between the fingers"
    name = i["memory"]["objects"][0]["name"]
    for s in y["task_steps"]:
        s["think"] = "The {block} lies on the table."
    for m in y["motion_steps"]:
        m["motion"] = "The {block} lies on the table. Goal: the gripper is just above the {block}. Move down."
    V.write_replies(run.dir, [{"chain_id": "so100_x-0", "type": "reply", "raw": "{}", "reply": y, "errors": [], "ask": Q.RULE, "try": 0}])
    got, _ = V.build_rows(tmp_path, "so100_x", "s")
    p = run.dir / "reasoning.parquet"
    pq.write_table(pa.Table.from_pylist(got), p)
    flags = [x for x in R.check(V, "so100_x", tmp_path, p, collections.Counter()) if x["kind"] in (R.EARLY, R.CARRIED)]
    assert [(x["frame"], x["column"], x["kind"], x["sentence"]) for x in flags] == [(8, "memory state", R.EARLY, f"{name}: on the table, between the fingers")]


def test_two_arms_in_the_request(tmp_path):
    yam_store(tmp_path, True)
    V.cmd_chains(args(tmp_path, source="yam_x"))
    run = V.SourceRun(tmp_path, "yam_x", "s", None)
    assert all(set(r) >= {"at_start", "back"} and not r["back"] for r in run.by_chain["yam_x-0"])
    assert "both arms are" in V.start_line("left,right") and "the left arm is" in V.start_line("left") and V.start_line("arm").startswith("still at")


HELD = "closed" + V.PART_WAY


def test_freed_on_the_way_back():
    """so100_v1 4207 and so100_v2 4162, 2701, 7254: "wait" was refused at the end, since the release fell between two keyframes, or the jaws shut on the way back."""
    f = lambda *x: rr.freed([dict(step_id=k, gripper=g, is_task=True, jaws=j, back=b) for k, (g, j, b) in enumerate(x)], V.arm_grippers)
    hold, part, shut = (HELD, "held", False), (V.PARTLY, None, False), ("closed", "empty", False)
    assert f(("open", "open", False), hold, part, shut, shut) == [3, 4] and f(("open", "open", False), hold, shut, shut) == [2, 3]
    assert f(("open", "open", False), hold, ("open", "open", False), ("closed", "shut", True), ("closed", "shut", True)) == [3, 4]
    assert f(("open", "open", False), hold, ("open", "open", False), ("open", "open", False), ("closed", "shut", False), ("closed", "shut", True)) == [5]          # it may carry a pen home: not before it is there
    tool = dict(is_task=True, back=False)                                                                                              # shut on a thin tool from the start
    krs = [dict(tool, step_id=0, gripper=HELD, jaws=None, unheld="start"), dict(tool, step_id=1, gripper=HELD, jaws=None, unheld="start"), dict(tool, step_id=2, gripper="open", jaws="open")]
    assert rr.freed(krs, V.arm_grippers) == [0, 1, 2]
    assert f(("open", "open", False), hold, ("open", "open", False), ("closed", "shut", False), ("closed", "shut", False)) == []       # it may have something thin
    assert f(("open", "open", False), hold, hold) == []


def jaws(o, told, pan):
    S = np.zeros((len(o), 7))
    S[:, 0], S[:, 6] = pan, o
    return R.Jaws(V, S, np.array(o, float), np.array(told, float), 1.0, "so100"), S


def test_way_back():
    o = [1.0] * 6 + [.4] * 6 + [1.0] * 4 + [.1] * 8
    told = [1.0] * 6 + [0.0] * 6 + [1.0] * 4 + [.08] * 8
    home, there = [0] * 3 + [60] * 13 + [0] * 8, [0] * 3 + [60] * 21
    assert Q.way_back(*jaws(o, told, home)) == 16
    slow = [0] * 3 + [60] * 16 + [0] * 5
    assert Q.way_back(*jaws(o, told, slow)) == 19                                    # shut at 16, on a pen perhaps, and home at 19
    assert Q.way_back(*jaws(o, told, there)) is None                                # it did not go back
    assert Q.way_back(*jaws(o, told[:16] + [0.0] * 8, home)) is None                # stopped wider than told: on something thin
    assert Q.way_back(*jaws(o[:12], told[:12], home[:12])) is None                  # no release
    assert Q.way_back(*jaws([1.0] * 16 + [.0] * 8, [1.0] * 16 + [0.0] * 8, home)) is None           # nothing was taken before: this may be the thing
    assert Q.way_back(*jaws(o[:16] + [.35] * 8, told[:16] + [.33] * 8, home)) is None                # as wide as the thing: it may have it again
    assert Q.way_back(*jaws(o[:-3] + [1.0] * 3, told[:-3] + [1.0] * 3, home)) is None               # they open again


def test_cables():
    for x in ("wrap the headphones", "wrap the cables", "coil up the black cable", "unwind the cord"):
        assert C.task(x), x
    for x in ("put the headphones in the box", "wrap the gift", "pull the plug from the switch port", "take the snack wrap", "place the cables in the bin", "roll the ball", "remove the keys from the keyring"):
        assert not C.task(x), x


@pytest.mark.parametrize("s", ("yam_molmoact", "yam_abc", "droid", "fractal", "so100_v2", "hydra", "fmb"))
def test_sources_without_reasoning(tmp_path, s, monkeypatch):
    """Whatever is on the disk, a marked table of new requests too: no publish, no plan, an empty export, and nothing for the loader."""
    monkeypatch.setattr("reason_look.FOUND", {})
    import v2_frames as F
    from common import write_parquet
    assert s in E.NO_REASONING and s not in M.TARGET_ROWS and s not in reason_modal.SOURCES.split(",") and set(reason_modal.NO_REASONING.split(",")) == set(E.NO_REASONING)
    assert s not in F.REASON_MIX and s not in F.REASON_ROBOT and F.DEFAULT_MIX[s] > 0                                       # its actions and video stay
    with pytest.raises(SystemExit, match=f"nothing published. {s}"):
        M.cmd_publish(SimpleNamespace(root=tmp_path, sources=f"so100_v1,{s}"))
    with pytest.raises(SystemExit, match=f"nothing planned. {s}"):
        M.cmd_plan(SimpleNamespace(root=tmp_path, sources=f"so100_v1,{s}", seed=0))
    d = tmp_path / "derived/reason-v2" / s / "label-off"
    d.mkdir(parents=True)
    write_parquet(pa.Table.from_pylist([dict(episode_index=e, frame=0, instruction=f"task {e}", instruction_matches_video=e != 1) for e in range(3)]).replace_schema_metadata({E.ASKED: b"sensors-16"}), d / "reasoning.parquet")
    assert "left out" in E.old_request(s, d / "reasoning.parquet")
    M.cmd_export(SimpleNamespace(root=tmp_path))
    out = tmp_path / "derived/reason-v2-clean/derived/reason-v2" / s / "label-off/reasoning.parquet"
    assert len(pq.read_table(out)) == 0 and E.mismatched(out) == {1: "task 1"}                   # what must stay out of the mix still does


def test_replies_of_the_rule_before(tmp_path, monkeypatch):
    """Nothing is labelled under the name of a run of another rule, also where it has no file yet. sensors9 was asked by sensors-10: it is built as it is, with no end step put back a second time; and never gone on with."""
    assert Q.RULE == "sensors-16" and Q.BUILDS == ("sensors-15", "sensors-14", "sensors-12", "sensors-10", "sensors-6") and Q.MENDS == ("sensors-6",)
    make_store(tmp_path)
    V.cmd_chains(args(tmp_path))
    mended = []
    monkeypatch.setattr(rr, "restore", lambda rep, *a: mended.append(rep["ask"]) or [])
    for rule in Q.BUILDS:
        with monkeypatch.context() as p:
            p.setattr(Q, "RULE", rule)
            p.setattr(Q, "SCHEMA", pa.schema([f for f in Q.SCHEMA if f.name not in ("at_start", "back")]))         # as its file was written
            run = V.SourceRun(tmp_path, "droid", rule, None)
            e = run.expects["droid-0"]
            V.write_replies(run.dir, [{"chain_id": "droid-0", "type": "reply", "raw": "{}", "reply": fake_reply(e["task_ids"], e["motion_ids"]), "errors": [], "ask": rule, "try": 0}])
        assert V.build_rows(tmp_path, "droid", rule)[0]
        with pytest.raises(SystemExit, match="new run name"):
            V.SourceRun(tmp_path, "droid", rule, None)
    assert mended == ["sensors-6"]
    for run in ("sensors15", "sensors9", "sensors6"):
        with pytest.raises(SystemExit, match=f"the run {run} goes by the rule"):
            V.SourceRun(tmp_path, "droid", run, None)
        assert not (V.out_root(tmp_path) / "droid" / f"label-{run}").exists()
