from friday.voice import SentenceChunker, clean_for_speech, speaker_id


def feed(text, step=3):
    c = SentenceChunker()
    out = []
    for i in range(0, len(text), step):
        out += c.push(text[i : i + step])
    return out + c.flush()


def test_sentences_split():
    assert feed("Sure thing. It's sunny today! Want more?") == ["Sure thing.", "It's sunny today!", "Want more?"]


def test_first_piece_cut_early_at_comma():
    parts = feed("Honestly that sounds rough, but tomorrow will be better I promise")
    assert parts[0] == "Honestly that sounds rough,"


def test_decimal_not_split():
    assert feed("It costs 3.50 today.") == ["It costs 3.50 today."]


def test_clean():
    assert clean_for_speech("**Hi** there 😀 `x`") == "Hi there x"


def test_male_voice_known():
    assert speaker_id("am_michael") >= 0
