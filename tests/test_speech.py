"""Guards on text that goes to TTS (no LLM calls)."""
from gtagent.agent.core import clean_speech, cut_after_question


def test_strips_tags_and_internal_codes():
    assert clean_speech("ऑर्डर वितरक D003 को भेज दिया।[END") == "ऑर्डर वितरक को भेज दिया।"
    assert clean_speech("[reply_in=Hindi] ठीक है <END>") == "ठीक है"
    assert "P007" not in clean_speech("P007 Saffola Gold 5 litre")


def test_one_question_per_turn():
    assert cut_after_question("12 ली थी, भेज दूँ?जी, बताइए? नहीं, बस यही दो।") == "12 ली थी, भेज दूँ?"
    assert cut_after_question("कुल ₹4,760. सब सही है?") == "कुल ₹4,760. सब सही है?"
    assert cut_after_question("Done, thank you.") == "Done, thank you."


def test_language_guard():
    from gtagent.agent.core import wrong_language
    assert wrong_language("पिछली बार 9 pcs Saffola Oats 1 kg लिए थे, वही भेज दूँ?", "English")
    assert not wrong_language("Parachute 500 ml, 12 pieces, total ₹2,112. Is that right?", "English")
    assert wrong_language("Great, could you let me know what you would like to order today?", "Hindi")
    assert not wrong_language("Parachute 500 ml, 12 piece?", "Hindi")   # brand-only Hindi reply is fine
    assert wrong_language("धन्यवाद Parachute", "Tamil")


def test_ids_and_decimals_not_spoken():
    assert clean_speech("आपका ऑर्डर ORD--CA227A प्लेस हो गया, कुल ₹2112.0") == "आपका ऑर्डर प्लेस हो गया, कुल ₹2112"
    assert clean_speech("Saffola Gold 1.5 litre") == "Saffola Gold 1.5 litre"
