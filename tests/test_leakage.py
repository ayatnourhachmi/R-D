from zerfew.data import LabelLeakageError, assert_texts_label_free, load_cora_tag


def test_compact_cora_has_no_injected_labels():
    graph = load_cora_tag(check_leakage=True)
    assert graph.num_nodes == 2708
    assert graph.num_classes == 7
    sample = graph.node_texts[0].lower()
    assert "[neural networks]" not in sample
    assert "category hint" not in sample


def test_detects_bracket_injection():
    names = ["Theory", "Neural Networks"]
    texts = ["paper about kernels [Theory]", "backprop study"]
    try:
        assert_texts_label_free(texts, [0, 1], names)
        raised = False
    except LabelLeakageError:
        raised = True
    assert raised


def test_detects_category_hint():
    names = ["Theory", "Neural Networks"]
    texts = ["Paper node 0. Category hint: 0", "other"]
    try:
        assert_texts_label_free(texts, [0, 1], names)
        raised = False
    except LabelLeakageError:
        raised = True
    assert raised


def test_allows_natural_topic_words():
    names = ["Theory", "Neural Networks"]
    texts = [
        "A study of computational complexity and automata",
        "Training multilayer neural networks with backpropagation",
    ]
    assert_texts_label_free(texts, [0, 1], names)
