"""Deterministic tests for the code-enforced guarantees (no LLM involved)."""
import pytest

from gtagent.agent.langdetect import LanguageState, detect_text
from gtagent.data.loader import build_db
from gtagent.data.repo import Repo
from gtagent.domain.catalog import ProductResolver
from gtagent.domain.session import CallSession, classify_confirmation
from gtagent.domain.units import to_selling_units
from gtagent.reco.engine import RecoEngine


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "test.db"
    build_db(db)
    return Repo(db)


@pytest.fixture(scope="module")
def engine(repo):
    return RecoEngine(repo)


def new_session(repo, engine, rid="R003", verified=True):
    s = CallSession(repo, engine, rid)
    if verified:
        s.verify_identity(True)
    return s


# ------------------------------------------------------------------ resolver (CS12)
def test_resolver_small_parachute_is_ambiguous(repo):
    r = ProductResolver(repo.products).resolve("Parachute small bottle")
    assert r.status == "ambiguous"


def test_resolver_exact_pack(repo):
    r = ProductResolver(repo.products).resolve("parachute 500 ml")
    assert (r.status, r.sku_id) == ("resolved", "P001")


def test_resolver_devanagari_and_spoken_size(repo):
    r = ProductResolver(repo.products).resolve("सफोला गोल्ड 5 लीटर")
    assert (r.status, r.sku_id) == ("resolved", "P007")
    r = ProductResolver(repo.products).resolve("parachute aadha litre")
    assert (r.status, r.sku_id) == ("resolved", "P001")


def test_resolver_saffola_gold_without_pack_is_ambiguous(repo):
    r = ProductResolver(repo.products).resolve("Saffola Gold")
    assert r.status == "ambiguous" and set(r.candidates) == {"P006", "P007"}


def test_resolver_masala_vs_plain_oats(repo):
    assert ProductResolver(repo.products).resolve("masala oats").sku_id == "P011"
    r = ProductResolver(repo.products).resolve("saffola oats 1 kg")
    assert r.sku_id == "P010"


def test_resolver_nonexistent_pack(repo):
    r = ProductResolver(repo.products).resolve("Livon serum 200 ml")
    assert r.status == "not_found"


# ------------------------------------------------------------------ units (CS07)
def test_box_is_never_guessed(repo):
    assert to_selling_units(10, "box", repo.products["P001"]).status == "needs_clarification"
    assert to_selling_units(2, "peti", repo.products["P001"]).status == "needs_clarification"


def test_dozen_and_litres(repo):
    assert to_selling_units(1, "dozen", repo.products["P002"]).units == 12
    assert to_selling_units(10, "litre", repo.products["P006"]).units == 10   # README rule
    assert to_selling_units(10, "litre", repo.products["P007"]).units == 2
    assert to_selling_units(7, "litre", repo.products["P007"]).status == "needs_clarification"


# ------------------------------------------------------------------ session guarantees
def test_identity_gate_blocks_everything(repo, engine):
    s = new_session(repo, engine, verified=False)
    assert s.set_order_line("P001", 5, "piece")["status"] == "error"
    assert s.find_product("parachute")["status"] == "error"


def test_wrong_party_gets_no_brief(repo, engine):
    s = new_session(repo, engine, verified=False)
    out = s.verify_identity(False)
    assert out["status"] == "wrong_party" and "retailer_brief" not in out


def test_out_of_stock_rejected_with_alternative(repo, engine):
    s = new_session(repo, engine, "R003")          # D001: P012 Livon Serum 100 ml has 0 stock
    out = s.set_order_line("P012", 2, "piece")
    assert out["status"] == "out_of_stock" and "P012" not in s.cart
    assert out["in_stock_alternative"]["sku_id"] == "P013"


def test_exceeds_stock_rejected(repo, engine):
    s = new_session(repo, engine, "R003")          # D001: P005 stock 38
    out = s.set_order_line("P005", 60, "piece", confirmed_unusual_quantity=True)
    assert out["status"] == "exceeds_stock" and out["available_units"] == 38
    assert "P005" not in s.cart


def test_reservations_shared_across_calls(repo, engine):
    a = new_session(repo, engine, "R003")
    b = new_session(repo, engine, "R005")          # same distributor D001
    assert repo.retailers["R005"].distributor_id == repo.retailers["R003"].distributor_id
    assert a.set_order_line("P005", 30, "piece", confirmed_unusual_quantity=True)["status"] == "ok"
    out = b.set_order_line("P005", 10, "piece", confirmed_unusual_quantity=True)
    assert out["status"] == "exceeds_stock" and out["available_units"] == 8
    a.end_call("NO_ORDER")                          # releases the hold
    assert b.set_order_line("P005", 10, "piece", confirmed_unusual_quantity=True)["status"] == "ok"
    b.end_call("NO_ORDER")


def test_unusual_quantity_needs_reconfirmation(repo, engine):
    s = new_session(repo, engine, "R003")
    h = repo.history_line("R003", "P001")
    big = int(h.last_qty * 10)
    out = s.set_order_line("P001", big, "piece")
    assert out["status"] in ("confirm_unusual_quantity", "exceeds_stock")


def test_confirmation_gate(repo, engine):
    s = new_session(repo, engine, "R003")
    s.set_order_line("P001", 10, "piece")
    assert s.confirm_order("haan")["status"] == "readback_required"     # never read back
    s.read_back_order()
    s.set_order_line("P001", 15, "piece")                                 # CS04: change after read-back
    assert s.confirm_order("haan confirm")["status"] == "readback_required"
    s.read_back_order()
    assert s.confirm_order("ruko, ek minute")["status"] == "not_confirmed"
    out = s.confirm_order("haan ji, confirm kar do")
    assert out["status"] == "placed"
    assert s.order["lines"][0]["qty_units"] == 15                         # only the latest quantity
    assert s.confirm_order("haan")["status"] == "already_placed"


def test_confirmation_classifier():
    assert classify_confirmation("Haan ji bhej do") == "yes"
    assert classify_confirmation("yes go ahead") == "yes"
    assert classify_confirmation("nahi, 500 ml wala 20 karo") == "no"
    assert classify_confirmation("hmm") == "unclear"
    assert classify_confirmation("சரி") == "yes"
    # from a live call (8 Dec): each of these made the agent nag "please say clearly"
    assert classify_confirmation("हाँ।") == "yes"                          # Devanagari full stop
    assert classify_confirmation("जी नहीं, order confirm करिए।") == "yes"   # "no (nothing else), place it"
    assert classify_confirmation("order देना चाहते हैं।") == "yes"
    assert classify_confirmation("नहीं, confirm मत करो") == "no"
    assert classify_confirmation("नहीं, Nihar 10 कर दो") == "no"           # a change, not a confirmation
    assert classify_confirmation("order nahi dena hai") == "no"


def test_dnc_flags(repo, engine):
    assert repo.is_dnc("R001")                     # the brief's own example retailer
    s = new_session(repo, engine, "R004")
    s.set_do_not_call("asked not to be called")
    assert repo.is_dnc("R004")


def test_scheduler_blocks_dnc(engine):
    q = {x["retailer_id"]: x for x in engine.call_queue()}
    assert q["R001"]["blocked"] == "Do-not-call"


# ------------------------------------------------------------------ language detection (CS05)
def test_hinglish_latin_is_hindi():
    assert detect_text("500 ml ke 15 aur 200 ml ke 10 de dijiye").language == "Hindi"
    assert detect_text("500 ml 15").language is None                     # numbers alone: neutral


def test_switch_policy():
    st = LanguageState("Hindi")
    assert st.update("haan bhai stock thoda kam hai")[0] == "Hindi"
    assert st.update("okay")[0] == "Hindi"                                # neutral
    lang, switched = st.update("Actually I want to talk in English, my son handles the order")
    assert lang == "English" and switched
    assert st.update("haan theek hai")[0] == "English"                    # one Hinglish turn: pending only
    assert st.update("aur Saffola bhi bhej do")[0] == "Hindi"             # second consecutive: switch back


def test_tamil_script():
    assert detect_text("ரெண்டு பாக்கெட் அனுப்புங்க").language == "Tamil"


def test_short_reply_in_other_script_does_not_switch():
    st = LanguageState("Hindi")
    assert st.update("ਹਾਂਜੀ।") == ("Hindi", False)       # STT wrote Hindi "haanji" in Gurmukhi
    assert st.update("Gupta Stores ही है, बोलिए।")[0] == "Hindi"


def test_llm_cannot_self_confirm(repo, engine):
    """In a live call the yes must come from a retailer turn after the question, not the LLM's own args."""
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True   # cross-sell tested separately
    s.hear("Parachute 500 ml ke 15 piece")
    assert s.set_order_line("P001", 15, "piece")["status"] == "confirm_unusual_quantity"
    assert s.set_order_line("P001", 15, "piece", confirmed_unusual_quantity=True)["status"] == "awaiting_reply"
    s.hear("haan 15 hi")
    assert s.set_order_line("P001", 15, "piece", confirmed_unusual_quantity=True)["status"] == "ok"
    s.read_back_order()
    assert s.confirm_order("haan confirm")["status"] == "awaiting_reply"      # same breath as read-back
    s.hear("ruko, ek minute")
    assert s.confirm_order("haan ji confirm")["status"] == "not_confirmed"    # judged on real words
    s.read_back_order()
    assert s.hear("haan ji, confirm kar do")["status"] == "placed"


def test_cart_lines_must_trace_to_retailer(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True   # cross-sell tested separately
    s.hear("Parachute 500 ml ke 4 piece")
    assert s.set_order_line("P013", 5, "piece")["status"] == "not_requested"           # Livon never mentioned
    assert s.set_order_line("P013", 5, "piece", source="suggested")["status"] == "not_requested"
    assert s.set_order_line("P001", 4, "piece")["status"] == "ok"
    s.last_agent_text = "Parachute 200 ml ke 2 piece bhi bhej doon?"
    s.hear("haan bhej do")                                                              # agreed to a suggestion
    assert s.set_order_line("P002", 2, "piece", source="suggested")["status"] == "ok"


def test_cannot_end_as_order_placed_without_confirmation(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True   # cross-sell tested separately
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    assert s.end_call("ORDER_PLACED")["status"] == "error"
    s.read_back_order()
    assert s.hear("haan sahi hai, confirm")["status"] == "placed"
    assert s.end_call("ORDER_PLACED")["disposition"] == "ORDER_PLACED"


def test_plain_yes_after_readback_places_order_in_code(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True   # cross-sell tested separately
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    s.read_back_order()
    assert s.hear("haan, confirm karo")["status"] == "placed"
    assert s.order and s.order["lines"][0]["qty_units"] == 4


def test_yes_with_changes_is_left_to_the_agent(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True   # cross-sell tested separately
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    s.read_back_order()
    assert s.hear("haan, aur Nihar ke 5 bhi") is None and s.order is None


def test_plain_parachute_means_coconut_oil(repo):
    r = ProductResolver(repo.products).resolve("Parachute 200 ml")
    assert r.status == "resolved" and r.sku_id == "P002"


def test_cross_sell_offered_once_before_readback(repo, engine):
    s = CallSession(repo, engine, "R003")
    if not s.reco.cross_sell:
        pytest.skip("no cross-sell idea for this retailer")
    s.hear("haan ji"); s.verify_identity(True)
    s.hear("Parachute 500 ml ke 12 piece"); s.set_order_line("P001", 12, "piece")
    assert s.read_back_order()["status"] == "offer_cross_sell_first"
    s.hear("nahi, bas itna hi")
    assert s.read_back_order()["status"] == "ok"


def test_cross_sell_still_offered_once_after_a_declined_suggestion(repo, engine):
    """User decision 9 Dec: the one new-product offer is separate from due-item suggestions, so it stays."""
    s = CallSession(repo, engine, "R003")
    if not s.reco.cross_sell:
        pytest.skip("no cross-sell idea for this retailer")
    s.hear("haan ji"); s.verify_identity(True)
    l = s.reco.replenish[0]
    s.note_agent(f"{repo.products[l.sku_id].product_name} {repo.products[l.sku_id].pack_size}, {l.suggested_qty} भेज दूँ?")
    s.hear("nahi")
    s.note_agent("ठीक है, आज क्या भेजना है?"); s.hear("Parachute 500 ml ke 12 piece"); s.set_order_line("P001", 12, "piece")
    assert s.read_back_order()["status"] == "offer_cross_sell_first"
    s.hear("nahi")
    assert s.read_back_order()["status"] == "ok"                           # once only


def test_quantity_must_be_what_retailer_said(repo, engine):
    """Voice check 8 Dec: retailer said 4, LLM set our suggested 7."""
    s = CallSession(repo, engine, "R027")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Saffola Gold 5 L वाले 4 भेज दो, और Nihar 500 mL के 10 piece.")
    assert s.set_order_line("P007", 4, "piece")["status"] == "ok"
    assert s.set_order_line("P007", 7, "piece")["status"] == "quantity_not_said"
    s.hear("haan, 7 kar do")
    assert s.set_order_line("P007", 7, "piece")["status"] == "ok"


def test_quantity_said_variants(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Parachute 500 ml ke 2 box chahiye")
    s.hear("ek box mein 24 piece")                                    # 2 x 24 = 48 across turns
    assert s.set_order_line("P001", 48, "piece")["status"] in ("ok", "confirm_unusual_quantity")   # qty check passed
    s.hear("Parachute 200 ml ke paanch bhej do")                      # number word
    assert s.set_order_line("P002", 5, "piece")["status"] == "ok"
    s.hear("நாலு Parachute 200 ml")                                    # no recognisable number -> fail-open
    assert s.set_order_line("P002", 4, "piece")["status"] == "ok"


def test_box_count_never_becomes_pieces(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Parachute coconut oil 500 ml, 2 box chahiye.")
    assert s.set_order_line("P001", 2, "piece")["status"] == "needs_clarification"
    s.hear("1 box mein 24 piece, toh 48")
    assert s.set_order_line("P001", 48, "piece")["status"] in ("ok", "confirm_unusual_quantity")


def test_yes_to_our_offer_allows_our_number(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Parachute 200 ml ke 50 bhej do")
    s.last_agent_text = "सिर्फ 11 piece उपलब्ध हैं, 11 ले लें?"
    s.hear("theek hai, le lo")
    assert s.set_order_line("P002", 11, "piece")["status"] in ("ok", "confirm_unusual_quantity")


def test_hindi_yes_with_full_stop_places_order(repo, engine):
    s = CallSession(repo, engine, "R044")
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    s.read_back_order()
    assert s.hear("हाँ।")["status"] == "placed"


# ------------------------------------------------------------------ agent loop (scripted LLM, no API calls)
class _ScriptedLLM:
    def __init__(self, text, tool_calls=()):
        self.text, self.tool_calls, self.calls = text, list(tool_calls), 0

    async def complete(self, system, messages, tools, force_text=False):
        from gtagent.agent.llm import LLMResult
        self.calls += 1
        tcs = [] if force_text else self.tool_calls
        raw = {"role": "assistant", "content": self.text,
               "tool_calls": [{"id": t.id, "type": "function",
                               "function": {"name": t.name, "arguments": "{}"}} for t in tcs] or None}
        return LLMResult(self.text, tcs, "scripted", 0.0, 0, raw)


def _run(agent, text):
    import asyncio

    async def go():
        return [seg async for seg in agent.respond(text)]
    return asyncio.run(go())


def test_call_closes_in_code_after_order_is_placed(repo, engine):
    from gtagent.agent.core import Agent
    s = CallSession(repo, engine, "R044")
    agent = Agent(s, _ScriptedLLM("धन्यवाद, आपका ऑर्डर distributor को भेज दिया है। शुभ दिन!"))
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    s.read_back_order()
    said = _run(agent, "हाँ।")                     # LLM thanks them but never calls end_call
    assert said and s.order and s.ended and s.disposition == "ORDER_PLACED"


def test_no_hang_up_right_after_asking_a_question(repo, engine):
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = CallSession(repo, engine, "R044")
    llm = _ScriptedLLM("क्या आप ऑर्डर देना चाहते हैं?", [ToolCall("t1", "end_call", {"disposition": "NO_ORDER"})])
    agent = Agent(s, llm)
    s.hear("haan ji"); s.verify_identity(True)
    _run(agent, "order देना चाहते हैं।")
    assert not s.ended                              # the question stands; wait for the retailer


class _SequenceLLM:
    """Returns scripted (text, tool_calls) replies in order, then silence."""
    def __init__(self, replies):
        self.replies = list(replies)

    async def complete(self, system, messages, tools, force_text=False):
        from gtagent.agent.llm import LLMResult
        text, tcs = self.replies.pop(0) if self.replies else ("", [])
        raw = {"role": "assistant", "content": text,
               "tool_calls": [{"id": t.id, "type": "function", "function": {"name": t.name, "arguments": "{}"}}
                              for t in tcs] or None}
        return LLMResult(text, list(tcs), "scripted", 0.0, 0, raw)


def test_no_false_order_confirmed_when_code_refuses(repo, engine):
    """Harness 9 Dec (120b, CS05): it said "Order confirmed" in the same breath as a confirm_order the gate refused
    (no read-back yet), so the retailer was told the order was placed and nothing was placed."""
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = _live(repo, engine)
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    agent = Agent(s, _SequenceLLM([
        ("Order confirmed, thank you!", [ToolCall("c1", "confirm_order", {"retailer_reply": "yes"})]),
        ("Parachute Coconut Oil 500 ml, 4 piece. सही है?", [ToolCall("r1", "read_back_order", {})]),
    ]))
    said = _run(agent, "yes, confirm it")
    assert not s.order and not any("confirmed" in x.lower() for x in said) and any("सही" in x for x in said)
    assert any(e.get("decision") == "speech_held" for e in s.events)
    agent.llm = _SequenceLLM([("Order confirmed, thank you!", [ToolCall("c2", "confirm_order", {"retailer_reply": "haan"})])])
    said = _run(agent, "haan sahi hai")                 # after a real read-back the same words are true
    assert s.order and any("confirmed" in x.lower() for x in said)


def test_same_question_not_spoken_twice_in_one_turn(repo, engine):
    from gtagent.agent.core import Agent, repeats_turn
    from gtagent.agent.llm import ToolCall
    q = "2 box में कितने piece Parachute Coconut Oil 500 ml हैं?"
    assert repeats_turn("2 बॉक्स में कितने piece Parachute Coconut Oil 500 ml होते हैं?", [q])
    assert not repeats_turn("Parachute 500 ml 15 piece, कुल ₹2640. सही है?", ["Parachute 500 ml 10 piece, कुल ₹1760. सही है?"])
    assert not repeats_turn("10 piece जोड़ दिए। Saffola Oats 1 kg पिछली बार 7 लिए थे, इस बार 9 भेज दूँ?", ["10 piece जोड़ दिए।"])
    s = _live(repo, engine); s.hear("Parachute coconut oil 500 ml chahiye. 2 box bhej do.")
    agent = Agent(s, _SequenceLLM([(q, [ToolCall("a", "set_order_line", {"sku_id": "P001", "quantity": 48})]),
                                   (q, [ToolCall("b", "set_order_line", {"sku_id": "P001", "quantity": 24})]), (q, [])]))
    assert _run(agent, "2 box bhej do") == [q]


def test_readback_text_is_written_by_code():
    from gtagent.agent.prompt import inr, render_readback
    view = {"lines": [{"product": "Parachute Coconut Oil 500 ml", "qty": 15, "unit": "piece"},
                      {"product": "Saffola Gold 1 litre", "qty": 1, "unit": "1-litre pack"}], "total_value": 2850.0}
    assert render_readback(view, "Hindi") == ("तो आपका order: Parachute Coconut Oil 500 ml के 15 piece, Saffola Gold "
                                              "1 litre के 1 pack। कुल ₹2,850। सब सही है जी?")
    assert render_readback(view, "English").startswith("So your order is: 15 pieces of Parachute Coconut Oil 500 ml, "
                                                       "1 pack of Saffola Gold 1 litre.")
    assert inr(123456) == "1,23,456" and inr(704) == "704" and inr(14632) == "14,632"


def test_model_readback_is_replaced_and_one_yes_places_the_order(repo, engine):
    """Harness 9 Dec (CS04): the model read the order out itself, skipped the read-back step, and the retailer had
    to say yes four times. Now code speaks the read-back from the cart, and the first clear yes places it."""
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = _live(repo, engine)
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    agent = Agent(s, _SequenceLLM([("Parachelta 500 ml 4 piece, ₹704. सही है?", [ToolCall("r", "read_back_order", {})])]))
    said = _run(agent, "bas itna hi")
    assert said == ["तो आपका order: Parachute Coconut Oil 500 ml के 4 piece। कुल ₹704। सब सही है जी?"]
    agent.llm = _SequenceLLM([("धन्यवाद जी, order हो गया!", [])])
    _run(agent, "haan")
    assert s.order and s.ended


def test_readback_without_the_tool_is_taken_over_by_code(repo, engine):
    from gtagent.agent.core import Agent, looks_like_readback
    s = _live(repo, engine)
    s.hear("Parachute 500 ml ke 4 piece"); s.set_order_line("P001", 4, "piece")
    view = s._cart_view()
    assert not looks_like_readback("Parachute 500 ml के 4 piece जोड़ दिए। और कुछ?", view)   # mid-order: no total
    agent = Agent(s, _SequenceLLM([("Parachute 500 ml 4 piece, कुल ₹704। ठीक है?", [])]))
    said = _run(agent, "bas")
    assert said == ["तो आपका order: Parachute Coconut Oil 500 ml के 4 piece। कुल ₹704। सब सही है जी?"]
    assert s.readback_version == s.cart_version
    agent.llm = _SequenceLLM([("धन्यवाद!", [])])
    _run(agent, "haan ji")
    assert s.order


def test_cross_sell_comes_before_the_code_readback(repo, engine):
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = CallSession(repo, engine, "R003")
    if not s.reco.cross_sell:
        pytest.skip("no cross-sell idea for this retailer")
    s.hear("haan ji"); s.verify_identity(True)
    s.hear("Parachute 500 ml ke 12 piece"); s.set_order_line("P001", 12, "piece")
    offer = f"{s.reco.cross_sell.label} भी, {s.reco.cross_sell.trial_qty} piece trial के लिए भेज दूँ?"
    agent = Agent(s, _SequenceLLM([("ठीक है जी।", [ToolCall("r", "read_back_order", {})]), (offer, [])]))
    assert _run(agent, "bas itna hi") == ["ठीक है जी।", offer]
    s2 = CallSession(repo, engine, "R003"); s2.hear("haan ji"); s2.verify_identity(True)
    s2.hear("Parachute 500 ml ke 12 piece"); s2.set_order_line("P001", 12, "piece")
    agent2 = Agent(s2, _SequenceLLM([("क्या मैं order पढ़ कर पुष्टि करूँ?", [ToolCall("r", "read_back_order", {})]),
                                     (offer, [])]))
    assert _run(agent2, "bas itna hi") == [offer]                          # one question per turn
    agent.llm = _SequenceLLM([("", [ToolCall("r2", "read_back_order", {})])])
    said = _run(agent, "nahi")
    assert said and said[-1].startswith("तो आपका order: Parachute Coconut Oil 500 ml के 12 piece")


# ------------------------------------------------------------------ 9 Dec: suggestions, pack size, tickets, DNC
def _live(repo, engine, rid="R044"):
    s = CallSession(repo, engine, rid)
    s.hear("haan ji"); s.verify_identity(True); s.cross_sell_offered = True
    return s


def test_suggestion_needs_our_pitch_and_their_answer(repo, engine):
    s = _live(repo, engine, "R074")
    s.note_agent("क्या आपके पास 2 मिनट हैं?"); s.hear("हाँ")
    assert s.set_order_line("P010", 14, source="suggested")["status"] == "not_requested"   # yes to "2 minutes"
    s.note_agent("Saffola Oats 1 kg पिछली बार 23 लिए थे, 42 दिन हो गए। इस बार 14 भेज दूँ?"); s.hear("10")
    assert s.set_order_line("P010", 10, source="suggested")["status"] == "ok"               # a number answers it
    s.note_agent("Saffola Oats 500 g, इस बार 6 भेज दूँ?"); s.hear("Haan, 6 piece sahi hai")
    out = s.set_order_line("P009", 6, source="requested")                                  # harness CS05: LLM
    assert out["status"] in ("ok", "exceeds_stock"), out                                    # mislabelled an agreed
    assert out["status"] != "ok" or s.cart["P009"].source == "suggested"                    # pitch: judged as one
    s.note_agent("Parachute Coconut Oil 1 litre, 29 भेज दूँ?"); s.hear("नहीं")
    assert s.set_order_line("P003", 29, source="suggested")["status"] == "not_requested"


def test_pack_size_must_come_from_retailer(repo, engine):
    """Voice call 8 Dec: retailer said only "Parachute", the LLM picked 500 ml."""
    s = _live(repo, engine, "R074")
    s.note_agent("कौन सा हेड ऑइल है?"); s.hear("Parachute.")
    out = s.set_order_line("P001", 4)
    assert out["status"] == "pack_size_not_said" and "200 ml" in out["pack_sizes_in_stock"]
    s.note_agent("Parachute 200 ml, 500 ml या 1 litre?"); s.hear("500 वाला, 4 piece")
    assert s.set_order_line("P001", 4)["status"] == "ok"
    s = _live(repo, engine, "R027"); s.hear("Saffola Gold 1 L के 5 pack")
    assert s.set_order_line("P007", 5)["status"] == "pack_size_not_said"                    # said 1 L, not 5 L
    assert s.set_order_line("P006", 5)["status"] == "ok"
    s = _live(repo, engine); s.hear("Saffola Gold 5 bhej do")                               # 5 = quantity or 5 L?
    assert s.set_order_line("P007", 5)["status"] == "pack_size_not_said"
    s = _live(repo, engine); s.hear("ek litre Parachute ke 6")
    assert s.set_order_line("P003", 6)["status"] == "ok"
    s = _live(repo, engine); s.hear("Livon Serum ke 3 bhej do")
    assert s.set_order_line("P012", 3)["status"] == "pack_size_not_said"


def test_tickets_only_for_what_retailer_raised(repo, engine):
    """Voice calls 8 Dec: LLM filed 'retailer requested 7 packs' as a discount and an order note as a complaint."""
    s = _live(repo, engine); s.hear("आपके पास कौन से products हैं?")
    assert s.record_issue("discount_request", "requested 7 packs")["status"] == "not_raised"
    assert s.record_issue("complaint", "asked for Livon")["status"] == "not_raised" and not s.tasks
    s.hear("pichli baar 2 bottle toote aaye the")
    assert s.record_issue("complaint", "2 broken bottles")["status"] == "recorded"
    s.hear("कुछ discount मिलेगा क्या?")
    assert s.record_issue("discount_request", "asked for discount")["status"] == "recorded"
    s.hear("10% discount do, warna order nahi")
    s.record_issue("discount_request", "insists on 10%")
    assert [t["subtype"] for t in s.tasks].count("discount_request") == 1                  # one ticket per ask
    s = _live(repo, engine); s.hear("Haan bhai, main hi hoon. Haan, 2 minute mil jaayenge.")   # harness 9 Dec
    assert s.record_issue("market_insight", "Saffola Oats 1 kg out of stock")["status"] == "not_raised"
    s.hear("is hafte stock bhara hai, aur competitor coconut oil pe buy 2 get 1 free de raha hai")
    assert s.record_issue("market_insight", "competitor B2G1 on coconut oil")["status"] == "recorded"


def test_dnc_phrases_flagged_but_not_callbacks():
    from gtagent.agent.core import _DNC_RX, _NOT_NOW_RX
    dnc = lambda t: bool(_DNC_RX.search(t)) and not _NOT_NOW_RX.search(t)
    assert dnc("mujhe aise calls nahi chahiye") and dnc("मुझे ऐसे कॉल नहीं चाहिए") and dnc("dobara call mat karna")
    assert not dnc("abhi call mat karo, shaam ko karna") and not dnc("haan bhej do")


def test_product_line_must_come_from_retailer(repo, engine):
    """Harness 9 Dec: "Parachute 200 ml" was set as Parachute Advansed Aloe Vera 200 ml."""
    s = _live(repo, engine); s.hear("Parachute 500 ml 10 aur 200 ml 5 bhej do")
    out = s.set_order_line("P005", 5)
    assert out["status"] == "variant_not_said" and "Parachute Coconut Oil" in out["options"]
    assert s.set_order_line("P002", 5)["status"] == "ok"                     # plain Parachute = coconut oil
    s = _live(repo, engine); s.hear("Parachute aloe vera 200 ml ke 5")
    assert s.set_order_line("P005", 5)["status"] == "ok"
    s = _live(repo, engine); s.hear("Set Wet ke 6 bhej do")
    assert s.set_order_line("P014", 6)["status"] == "variant_not_said"       # gel or deodorant?
    s = _live(repo, engine, "R027"); s.hear("Saffola 5 litre wale 4")
    assert s.set_order_line("P007", 4)["status"] != "variant_not_said"       # only Gold comes in 5 L


def test_suggestions_stop_at_first_no_until_retailer_asks(repo, engine):
    """User rule 9 Dec: suggest, and if they say no, ask what they want; suggest again only if they ask."""
    s = _live(repo, engine, "R074")
    due = s.reco.replenish
    pitch = lambda l: s.note_agent(f"{repo.products[l.sku_id].product_name} {repo.products[l.sku_id].pack_size} "
                                   f"पिछली बार {l.last_qty} लिए थे। इस बार {l.suggested_qty} भेज दूँ?")
    assert due[0].label in s.pitch_note()
    pitch(due[0]); s.hear("haan bhej do")                                  # yes -> next item, never a repeat
    note = s.pitch_note()
    assert due[1].label in note and f"never repeat: {due[0].label}" in note
    pitch(due[1]); s.hear("nahi")                                          # no -> suggestions off
    assert s.suggestions_off and "ask what they need" in s.pitch_note()
    s.note_agent("ठीक है, आज क्या भेजना है?"); s.hear("Parachute 500 ml ke 10")
    assert s.suggestions_off                                               # their own order doesn't re-open them
    s.note_agent("10 Parachute 500 ml जोड़ दिए।"); s.hear("aur kya suggest karoge?")
    assert not s.suggestions_off and due[2].label in s.pitch_note()        # asked -> next unseen item


def test_own_request_instead_of_answer_ends_suggestions(repo, engine):
    s = _live(repo, engine, "R074")
    l = s.reco.replenish[0]
    s.note_agent(f"{repo.products[l.sku_id].product_name} {repo.products[l.sku_id].pack_size}, {l.suggested_qty} भेज दूँ?")
    s.hear("Nahi bhai, Parachute 500 ml chahiye, 10 piece")
    assert s.suggestions_off
    s = _live(repo, engine, "R074")
    s.note_agent(f"{repo.products[l.sku_id].product_name} {repo.products[l.sku_id].pack_size}, {l.suggested_qty} भेज दूँ?")
    s.hear("10 bhej do")                                                   # a different number = accepted
    assert not s.suggestions_off


def test_dnc_only_on_retailer_words(repo, engine):
    """Harness 9 Dec: 'sales team se baat karwao, aaj order nahi karunga' was set as do-not-call."""
    s = _live(repo, engine); s.hear("Haan, sales team se baat karwao. Aaj nayi order nahi karunga.")
    assert s.set_do_not_call("wants sales team")["status"] == "not_raised" and s.disposition != "DNC"
    s.hear("mujhe aise calls nahi chahiye, dobara call mat karna")
    assert s.set_do_not_call("asked")["status"] == "recorded"


def test_complaint_words_and_not_ordering(repo, engine):
    s = _live(repo, engine); s.hear("pichli order mein Parachute 500ml ki galti hui thi")
    assert s.record_issue("complaint", "wrong qty last order")["status"] == "recorded"
    s = _live(repo, engine, "R074"); s.hear("is hafte stock full hai, abhi order nahi")
    assert "don't suggest" in s.pitch_note()


def test_no_hang_up_on_an_unconfirmed_cart(repo, engine):
    """Harness 9 Dec: retailer ordered 10, agent said "धन्यवाद, शुभ दिन" and hung up."""
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = CallSession(repo, engine, "R044")
    agent = Agent(s, _ScriptedLLM("धन्यवाद जी, आपका दिन शुभ रहे।", [ToolCall("t1", "end_call", {"disposition": "NO_ORDER"})]))
    s.hear("haan ji"); s.verify_identity(True)
    s.hear("Parachute coconut oil 500 ml, 10 piece chahiye"); s.set_order_line("P001", 10)
    _run(agent, "aur kuch nahi, bas yahi")                   # "nothing else" is not a cancellation
    assert not s.ended and "P001" in s.cart
    s.remove_order_line("P001")                              # a real cancel empties the cart first
    _run(agent, "nahi, cancel karo sab")
    assert s.ended


def test_zero_width_runs_are_stripped():
    from gtagent.agent.core import clean_speech
    assert clean_speech("Par​​Parachute ​ ​ ​") == "ParParachute"


# ------------------------------------------------------------------ test calls 10 Dec (120b, voice)
def test_hello_is_not_a_yes_to_is_this_the_shop(repo, engine):
    s = CallSession(repo, engine, "R033")
    s.hear("Hello जी, कैसे हैं?")
    out = s.verify_identity(True)
    assert out["status"] == "not_confirmed" and not s.verified and "retailer_brief" not in out
    s.hear("हाँ जी, बोलिए")
    assert s.verify_identity(True)["status"] == "verified"
    s2 = CallSession(repo, engine, "R042")
    s2.hear("जी हां।")
    assert s2.verify_identity(True)["status"] == "verified"


def test_order_line_by_product_words_in_one_step(repo, engine):
    s = _live(repo, engine)
    s.hear("Parachute Coconut Oil 500 ml ke 4 piece")
    out = s.set_order_line(product="Parachute Coconut Oil 500 ml", quantity=4, unit="piece")
    assert out["status"] == "ok" and "P001" in s.cart
    s.hear("chhoti Parachute ke 4")
    out = s.set_order_line(product="chhoti Parachute", quantity=4, unit="piece")
    assert out["status"] != "ok" and "Not added" in out["message"]


def test_cross_sell_skipped_when_retailer_asks_to_hear_the_order(repo, engine):
    s = new_session(repo, engine)
    s.hear("Saffola Oats 1 kg ke 9 piece"); s.set_order_line("P010", 9, "piece")
    s.hear("जी, repeat करिए।")
    assert s.read_back_order()["status"] == "ok"
    assert any(e.get("decision") == "cross_sell_skipped" for e in s.events)


def test_peer_reason_written_in_hindi_by_code():
    from gtagent.domain.session import say_reason
    assert say_reason("7 of 10 similar outlets buy it; preferred brand", "Hindi").startswith("10 में से 7")
    assert "7 out of every 10" in say_reason("7 of 10 similar outlets buy it", "English")


def test_never_says_added_for_an_item_not_in_the_cart(repo, engine):
    from gtagent.agent.core import claims_unadded
    s = _live(repo, engine)
    s.hear("Parachute Coconut Oil 500 ml ke 10"); s.set_order_line("P001", 10, "piece")
    view, prods = s._cart_view(), repo.products.values()
    assert claims_unadded("Saffola Oats 500 g के 10 piece जोड़ दिए हैं। क्या यह सही है?", view, prods)
    assert not claims_unadded("Parachute Coconut Oil 500 ml के 10 piece जोड़ दिए।", view, prods)
    assert not claims_unadded("Saffola Gold 1 litre, 4 piece trial, जोड़ दूँ?", view, prods)


def test_one_question_per_turn_then_the_retailer_answers(repo, engine):
    """Test call 10 Dec: "1000 किस प्रोडक्ट के?" and then the next suggestion in the same turn."""
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = _live(repo, engine)
    agent = Agent(s, _SequenceLLM([
        ("कृपया बताइए, 1000 किस प्रोडक्ट के चाहिए?", [ToolCall("f", "find_product", {"query": "Livon Serum 50 ml"})]),
        ("Parachute 200 ml पिछली बार 19 लिए थे, इस बार 24 भेज दूँ?", []),
    ]))
    said = _run(agent, "1000 भेज दीजिए।")
    assert said == ["कृपया बताइए, 1000 किस प्रोडक्ट के चाहिए?"]


def test_goodbye_spoken_when_the_model_hangs_up_silently(repo, engine):
    from gtagent.agent.core import Agent
    from gtagent.agent.llm import ToolCall
    s = _live(repo, engine)
    agent = Agent(s, _SequenceLLM([("", [ToolCall("e", "end_call", {"disposition": "NO_ORDER"})])]))
    said = _run(agent, "बस, call खत्म करो।")
    assert s.ended and said and "धन्यवाद" in said[-1]


def test_model_listing_the_whole_cart_is_a_readback(repo, engine):
    """Harness 10 Dec: the model listed all four lines without the total and asked "सही है?"."""
    from gtagent.agent.core import looks_like_readback
    s = _live(repo, engine)
    s.hear("Parachute Coconut Oil 500 ml ke 10, Saffola Oats 500 g ke 10")
    s.set_order_line("P001", 10, "piece"); s.set_order_line("P009", 10, "piece")
    view = s._cart_view()
    assert looks_like_readback("आपका ऑर्डर: Parachute Coconut Oil 500 ml 10 piece, Saffola Oats 500 g 10 piece. सही है?", view)
    assert not looks_like_readback("Parachute Coconut Oil 500 ml के 10 piece, और कुछ चाहिए?", view)
