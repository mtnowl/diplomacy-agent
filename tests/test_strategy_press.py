from conftest import COUNTRIES, make_state
from test_obeying import said

from diplobot.memory import Agreement, GameMemory
from diplobot.orders import unit_options
from diplobot.press import Interpretation, Negotiator, Proposal
from diplobot.strategy import Planner, Relations


def test_every_planned_order_is_legal_for_every_power(gmap, game_json):
    for country in COUNTRIES:
        for seed in range(25):
            s = make_state(gmap, game_json, country)
            plan = Planner(s, Relations(), seed=seed).plan()
            assert len(plan.orders) == len(s.my_units)
            legal = {u: set(unit_options(s, u)) for u in s.my_units}
            moves = []
            for u, o in zip(s.my_units, plan.orders):
                assert o in legal[u], f"{country}: {o.describe(s)} not legal"
                if o.type == "Move":
                    moves.append(gmap.parent(o.to))
            assert len(moves) == len(set(moves)), f"{country}: two units move to the same place"
            pairs = {(gmap.parent(u.terr), gmap.parent(o.to)) for u, o in zip(s.my_units, plan.orders)
                     if o.type == "Move"}
            assert not any((b, a) in pairs for a, b in pairs), f"{country}: own units swap places"


def test_planner_respects_dmz_and_peace(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    burgundy = gmap.find("Burgundy")
    for seed in range(10):
        plan = Planner(s, Relations(dmz={burgundy}), seed=seed).plan()
        assert all(not (o.type == "Move" and gmap.parent(o.to) == burgundy) for o in plan.orders)
    # at peace with England: France's fleet shouldn't head for the Channel... at least not into English centres
    s2 = make_state(gmap, game_json, "France", units=[("France", "Fleet", "English Channel"),
                                                      ("England", "Army", "London")])
    for seed in range(10):
        plan = Planner(s2, Relations(peace={COUNTRIES["England"]}), seed=seed).plan()
        assert all(not (o.type == "Move" and gmap.parent(o.to) == gmap.find("London")) for o in plan.orders)


def test_planner_keeps_promised_support(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Burgundy"), ("France", "Army", "Paris"), ("Germany", "Army", "Ruhr"),
        ("England", "Army", "Belgium")])
    rel = Relations(promised_supports=[(COUNTRIES["Germany"], gmap.find("Ruhr"), gmap.find("Belgium"))])
    plan = Planner(s, rel, seed=1).plan()
    assert any(o.type == "Support move" and o.frm == gmap.find("Ruhr") and o.to == gmap.find("Belgium")
               for o in plan.orders)


def test_negotiator_decides_supports_by_legality(gmap, game_json):
    s = make_state(gmap, game_json, "France", units=[
        ("France", "Army", "Burgundy"), ("France", "Fleet", "Brest"), ("Germany", "Army", "Ruhr"),
        ("England", "Army", "Belgium")])
    mem = GameMemory(game_id=1, country=COUNTRIES["France"])
    nego = Negotiator(None, s, mem)
    ok = nego.decide(COUNTRIES["Germany"], Interpretation("", [
        Proposal("support_request", frm=gmap.find("Ruhr"), to=gmap.find("Belgium"))]), None)
    assert ok[0].accepted
    assert mem.active(s.turn, kind="support")
    bad = nego.decide(COUNTRIES["Germany"], Interpretation("", [
        Proposal("support_request", frm=gmap.find("Ruhr"), to=gmap.find("Burgundy"))]), None)
    assert not bad[0].accepted and "our own unit" in bad[0].reason
    unreachable = nego.decide(COUNTRIES["Germany"], Interpretation("", [
        Proposal("support_request", frm=gmap.find("Ruhr"), to=gmap.find("Kiel"))]), None)
    assert not unreachable[0].accepted


def test_peace_and_pending_proposals(gmap, game_json):
    s = make_state(gmap, game_json, "France")
    mem = GameMemory(game_id=1, country=COUNTRIES["France"])
    nego = Negotiator(None, s, mem)
    d = nego.decide(COUNTRIES["Italy"], Interpretation("", [Proposal("peace")]), None)
    assert d[0].accepted and not d[0].redundant
    again = nego.decide(COUNTRIES["Italy"], Interpretation("", [Proposal("peace")]), None)
    assert again[0].redundant
    # we proposed a DMZ to Germany; "sounds good" settles it
    mem.pending[str(COUNTRIES["Germany"])] = {"turn": 0, "text": "Keep Burgundy empty?", "proposals": [
        {"type": "dmz", "territories": [gmap.find("Burgundy")], "against": None}]}
    nego.llm = said(answer_to_our_proposal="accept")
    interp = nego.interpret(COUNTRIES["Germany"], "Sounds good to me!")
    assert interp.answer_to_ours == "accept"
    assert nego.settle_pending(COUNTRIES["Germany"], interp)
    rel = mem.relations(s.turn, "0-Diplomacy")
    assert gmap.find("Burgundy") in rel.dmz and COUNTRIES["Italy"] in rel.peace


def test_memory_roundtrip(tmp_path):
    mem = GameMemory(game_id=3, country=2)
    mem.add_agreement(Agreement(kind="dmz", country=4, made_turn=0, expires_turn=2, territories=[48]))
    mem.adjust_trust(4, 0.2)
    path = tmp_path / "m.json"
    mem.save(path)
    back = GameMemory.load(path, 3, 2)
    assert back.agreements[0].territories == [48] and back.get_trust(4) == 0.7
    assert GameMemory.load(path, 3, 5).agreements == []   # different country: fresh memory


def test_partial_acceptance_only_settles_what_was_accepted(gmap, game_json):
    s = make_state(gmap, game_json, "Austria")
    mem = GameMemory(game_id=1, country=COUNTRIES["Austria"])
    nego = Negotiator(None, s, mem)
    russia = COUNTRIES["Russia"]
    mem.pending[str(russia)] = {"turn": 0, "text": "Peace, and keep Rumania and Galicia empty?", "proposals": [
        {"type": "peace", "territories": [], "against": None},
        {"type": "dmz", "territories": [gmap.find("Rumania"), gmap.find("Galicia")], "against": None}]}
    nego.llm = said(answer_to_our_proposal="partial", accepted_kinds=["peace"])
    interp = nego.interpret(russia, "Yes to peace, but I won't keep Rumania empty.")
    assert interp.answer_to_ours == "partial"
    made = nego.settle_pending(russia, interp)
    assert made == ["peace"]
    assert not mem.active(0, kind="dmz")


def test_planner_supports_an_attack_it_can_win(gmap, game_json):
    # France: A Burgundy and A Ruhr next to a lone German army in Munich (a centre Germany owns)
    s = make_state(gmap, game_json, "France", turn=1, turn_text="Autumn, 1901", units=[
        ("France", "Army", "Burgundy"), ("France", "Army", "Ruhr"), ("Germany", "Army", "Munich")],
        owners={"Munich": "Germany", "Paris": "France", "Marseilles": "France", "Brest": "France",
                **{t: "France" for t in ("Belgium", "Holland", "Kiel", "Berlin", "Denmark", "Spain", "Portugal",
                                         "Sweden", "Norway", "Tunis", "Vienna", "Venice", "Trieste", "Rome",
                                         "Naples", "Budapest", "Warsaw")}})
    supported = 0
    for seed in range(10):
        plan = Planner(s, Relations(target=COUNTRIES["Germany"]), seed=seed).plan()
        moves = [o for o in plan.orders if o.type == "Move" and o.to == gmap.find("Munich")]
        sups = [o for o in plan.orders if o.type == "Support move" and o.to == gmap.find("Munich")]
        if moves and sups:
            supported += 1
            assert sups[0].frm == moves[0].terr
    assert supported >= 8


def test_abbreviations_are_spelled_out_for_the_model(gmap):
    assert gmap.expand_abbreviations("ally with me, give me rum") == "ally with me, give me rum (Rumania)"
    assert gmap.expand_abbreviations("A Mun - Bur, F Nth -> Hol") == \
        "A Mun (Munich) - Bur (Burgundy), F Nth (North Sea) -> Hol (Holland)"
    assert gmap.expand_abbreviations("let's ally against AUS") == "let's ally against AUS (Austria)"
    assert gmap.expand_abbreviations("keep Burgundy empty") == "keep Burgundy empty"
    # everyday words stay words unless they read as an order
    assert gmap.expand_abbreviations("war with Austria, thanks bud, are you a bot?") == \
        "war with Austria, thanks bud, are you a bot?"
    assert gmap.expand_abbreviations("A Mos-War") == "A Mos (Moscow)-War (Warsaw)"
    assert gmap.country_id("tur") == COUNTRIES["Turkey"]


def test_order_notation_is_spelled_out_for_the_model(gmap):
    x = gmap.expand_abbreviations
    # supports, convoys and holds
    assert x("mar s par-bur") == "mar (Marseilles) s (supports) par (Paris)-bur (Burgundy)"
    assert x("A Par S A Mar") == "A Par (Paris) S (supports) A Mar (Marseilles)"
    assert x("F ENG C A PIC - BEL") == "F ENG (English Channel) C (convoys) A PIC (Picardy) - BEL (Belgium)"
    assert x("bre h, par h and mar h") == "bre (Brest) h (holds), par (Paris) h (holds) and mar (Marseilles) h (holds)"
    # coasts, including Bulgaria's east coast, which webDiplomacy calls its North Coast
    assert x("F StP(sc) - Bot") == "F StP(sc) (St. Petersburg (South Coast)) - Bot (Gulf of Bothnia)"
    assert x("F Spa/nc - Mao") == "F Spa/nc (Spain (North Coast)) - Mao (Mid-Atlantic Ocean)"
    assert x("Bul EC - Con") == "Bul EC (Bulgaria (North Coast)) - Con (Constantinople)"
    # "eng" is the English Channel where a unit goes, and ambiguous otherwise
    assert x("don't go to eng") == "don't go to eng (English Channel)"
    assert x("war with eng") == "war with eng (England or English Channel)"
    assert x("stay out of the channel") == "stay out of the channel (English Channel)"
    # letters that aren't order notation stay as they are
    for text in ("I'll support you", "its a deal", "s'il vous plait", "c'mon, hold on"):
        assert x(text) == text


def test_only_the_reader_sees_spelled_out_abbreviations(gmap, game_json):
    class Recorder:
        def __init__(self):
            self.prompts = []

        def chat_json(self, messages, **kw):
            self.prompts.append(messages[-1]["content"])
            return {"summary": "", "proposals": []}

        def chat(self, messages, **kw):
            self.prompts.append(messages[-1]["content"])
            return "ok"

    s = make_state(gmap, game_json, "Turkey")
    llm = Recorder()
    nego = Negotiator(llm, s, GameMemory(game_id=1, country=COUNTRIES["Turkey"]))
    interp = nego.interpret(COUNTRIES["Russia"], "ally with me, give me rum")
    nego.compose_reply(COUNTRIES["Russia"], "ally with me, give me rum", nego.decide(COUNTRIES["Russia"], interp, None))
    reading, writing = llm.prompts
    assert "give me rum (Rumania)" in reading
    # the writer sees the message as written: given the spelled-out version, it copies the brackets into its reply
    assert "give me rum" in writing and "(Rumania)" not in writing


def test_we_write_territories_as_abbreviations(gmap):
    a = gmap.abbreviate
    assert a("Orders: F St. Petersburg (South Coast) moves out; A Paris -> Picardy; F Black Sea supports "
             "Bulgaria -> Rumania.") == "Orders: F StP/sc moves out; A Par -> Pic; F BLA supports Bul -> Rum."
    assert a("Agreed: F Spain (North Coast) -> Mid-Atlantic Ocean; F Bulgaria (North Coast) holds") == \
        "Agreed: F Spa/nc -> MAO; F Bul/ec holds"
    # seas in capitals, so the Channel isn't mistaken for England; "the" goes, as players write it
    assert a("I'll stay out of the English Channel, England, and the channel too.") == \
        "I'll stay out of ENG, England, and ENG too."
    assert a("My fleet in the North Sea will support you into Belgium.") == "My fleet in NTH will support you into Bel."
    # what is already short, and countries, stay as written
    assert a("bur and par stay; peace with Turkey") == "bur and par stay; peace with Turkey"


def test_messages_go_out_abbreviated(gmap, game_json):
    from test_personas import _bot
    s = make_state(gmap, game_json, "France")
    sent = []
    bot = _bot()
    bot.client.send_message = lambda game_id, frm, to, text: sent.append(text)
    mem = GameMemory(game_id=1, country=s.me)
    bot._send_raw(s, mem, COUNTRIES["England"], "Agreed: A Paris -> Burgundy.", "")
    assert sent == ["Agreed: A Par -> Bur."]
    assert mem.conversation(COUNTRIES["England"])[-1]["text"] == "Agreed: A Par -> Bur."    # remembered as sent
