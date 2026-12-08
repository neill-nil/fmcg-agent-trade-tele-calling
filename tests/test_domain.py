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
