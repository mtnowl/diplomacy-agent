"""Questions about the bot's plans: a persona that shares its plans answers from the orders it will really give."""
from conftest import COUNTRIES, make_state
from test_obeying import FakeLLM

from diplobot.memory import Agreement, GameMemory
from diplobot.orders import Order
from diplobot.press import Negotiator, plan_brief
from diplobot.strategy import Plan, Planner

RUSSIA, ITALY, GERMANY = (COUNTRIES[c] for c in ("Russia", "Italy", "Germany"))


def austria(gmap, game_json):
    return make_state(gmap, game_json, "Austria", units=[
        ("Austria", "Army", "Trieste"), ("Austria", "Army", "Vienna"), ("Italy", "Army", "Venice"),
        ("Russia", "Army", "Galicia"), ("Germany", "Army", "Munich")],
        owners={"Venice": "Italy", "Trieste": "Austria", "Vienna": "Austria", "Munich": "Germany"})


def ask(s, mem, reading, persona="obedient", text="what are your plans?"):
    llm = FakeLLM({"summary": "", "proposals": [reading]}, reply="Here's what I'm thinking.")
    nego = Negotiator(llm, s, mem, persona=persona, plan_seed=7)
    decisions = nego.decide(RUSSIA, nego.interpret(RUSSIA, text), None)
    return nego, llm, nego.compose_reply(RUSSIA, text, decisions)


def test_obedient_bots_answer_with_the_orders_they_will_give(gmap, game_json):
    s = austria(gmap, game_json)
    mem = GameMemory(game_id=1, country=s.me)
    mem.add_agreement(Agreement(kind="directive", country=RUSSIA, made_turn=0, expires_turn=99, action="attack",
                                against=ITALY, exclusive=True))
    nego, llm, reply = ask(s, mem, {"type": "plans"})
    rel = mem.relations(0, "0-Diplomacy")
    plan = Planner(s, rel, seed=7).plan()
    assert reply.endswith("Plan this turn: " + "; ".join(o.describe(s) for o in plan.orders) + ".")
    prompt = llm.prompts[-1]
    assert plan_brief(s, rel, plan) in prompt
    assert "attack Italy and nobody else" in prompt
    assert "Germany's units: A Munich" in prompt          # the whole board, for talking strategy
    assert "be open and honest about your plans" in nego._system_prompt()


def test_other_questions_are_answered_from_the_plan_without_listing_it(gmap, game_json):
    s = austria(gmap, game_json)
    _, llm, reply = ask(s, GameMemory(game_id=1, country=s.me), {"type": "question"}, text="how's it going?")
    assert "Plan this turn" not in reply
    assert "Your plans as things stand" in llm.prompts[-1]


def test_standard_bots_keep_their_plans_to_themselves(gmap, game_json):
    s = austria(gmap, game_json)
    nego, llm, reply = ask(s, GameMemory(game_id=1, country=s.me), {"type": "plans"}, persona=None)
    assert "Plan this turn" not in reply
    assert "Your plans" not in llm.prompts[-1]
    assert "never reveal your full plans" in nego._system_prompt()


def test_plan_brief_says_whose_centres_and_units_the_orders_hit(gmap, game_json):
    s = austria(gmap, game_json)
    rel = GameMemory(game_id=1, country=s.me).relations(0, "0-Diplomacy")
    rel.target = ITALY
    f = gmap.find
    orders = [Order("Move", f("Trieste"), to=f("Venice"), unit_type="Army"),
              Order("Support move", f("Vienna"), to=f("Bohemia"), frm=f("Munich"), unit_type="Army")]
    rel.aims = {f("Venice"), f("Serbia")}
    rel.spared = {GERMANY}
    assert plan_brief(s, rel, Plan(orders=orders)) == (
        "Your own goals (you chose them and revise them as the game goes on; a player can change them): "
        "expand against Italy; go for Serbia, Venice.\n"
        "Goals and agreements from players: leave Germany alone.\n"
        "Your orders for this phase: A Trieste -> Venice (attacks Italy's army there, Italy's supply centre); "
        "A Vienna supports Munich -> Bohemia (helps Germany).")


def test_a_question_the_reader_files_under_nothing_is_still_answered_from_the_plan(gmap, game_json):
    """The model sometimes returns no proposals for a bare "what are your plans?": the reply still knows the plan."""
    s = austria(gmap, game_json)
    llm = FakeLLM({"summary": "", "proposals": []})
    nego = Negotiator(llm, s, GameMemory(game_id=1, country=s.me), persona="obedient", plan_seed=7)
    decisions = nego.decide(RUSSIA, nego.interpret(RUSSIA, "what are your plans?"), None)
    nego.compose_reply(RUSSIA, "what are your plans?", decisions)
    assert [d.proposal.type for d in decisions] == ["other"]
    assert "Your plans as things stand" in llm.prompts[-1]
