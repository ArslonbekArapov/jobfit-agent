from jobfit.skills import extract_skills, related_skills


def test_aliases_map_to_canonical_names():
    assert {"scikit-learn", "pytorch", "kubernetes"} <= extract_skills("sklearn, torch and k8s")


def test_special_characters():
    skills = extract_skills("Strong C++ and C# developer")
    assert {"c++", "c#"} <= skills


def test_java_is_not_javascript():
    assert "java" not in extract_skills("We write JavaScript")
    assert "javascript" in extract_skills("We write JavaScript")


def test_common_words_are_not_skills():
    text = "The rest of the team will go to market; we spring into action and keep monitoring quality."
    skills = extract_skills(text)
    assert not {"rest api", "go", "spring", "monitoring"} & skills


def test_capitalised_framework_names_are_skills():
    assert {"rest api", "spring"} <= extract_skills("Build REST services with Spring Boot")


def test_implied_skills():
    assert {"rest api", "python"} <= extract_skills("Built a FastAPI service")


def test_related_skills_are_symmetric():
    assert "tensorflow" in related_skills("pytorch")
    assert "pytorch" in related_skills("tensorflow")
    assert related_skills("excel") == set()


def test_empty_text():
    assert extract_skills("") == set()
