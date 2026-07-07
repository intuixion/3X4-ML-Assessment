from recipe_agent.data.quantity_normalize import normalize_ingredient_line


def test_flags_and_fixes_mangled_half():
    normalized, flagged = normalize_ingredient_line("12 c. milk")
    assert flagged is True
    assert normalized == "1/2 c. milk"


def test_flags_and_fixes_mangled_quarter_cup():
    normalized, flagged = normalize_ingredient_line("14 c. sugar")
    assert flagged is True
    assert normalized == "1/4 c. sugar"


def test_does_not_flag_plausible_whole_count():
    normalized, flagged = normalize_ingredient_line("12 eggs")
    assert flagged is False
    assert normalized == "12 eggs"


def test_does_not_false_positive_on_larger_numbers():
    normalized, flagged = normalize_ingredient_line("112 c. flour")
    assert flagged is False
    assert normalized == "112 c. flour"


def test_leaves_already_correct_fraction_alone():
    normalized, flagged = normalize_ingredient_line("1/2 c. butter")
    assert flagged is False
    assert normalized == "1/2 c. butter"
