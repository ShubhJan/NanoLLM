"""Run from the repository root with python -m streamlit run playground/app.py."""

from contextlib import contextmanager
from pathlib import Path
import sys

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from playground import lab, reports, views

st.set_page_config(page_title="NanoLLM Lab", layout="wide")
st.html(Path(__file__).with_name("style.css"))

PAGES = {
    "Generate": ("Text generation", "Write a prompt and explore how your model continues it."),
    "Tokens": ("Tokenization", "Inspect the saved vocabulary for the selected model."),
    "Attention": ("Attention map", "Inspect one decoder layer and head at a time."),
    "Next token": ("Next-token probabilities", "Follow the last position from logits to sampled candidates."),
    "Research": ("Research results", "Explore training curves and held-out results by dataset."),
}
ICONS = ("edit_note", "data_array", "grid_on", "bar_chart", "science")
DATA_ERRORS = (ValueError, TypeError, KeyError, OSError, RuntimeError, IndexError, OverflowError)


@st.cache_resource(show_spinner=False)
def cached_model(run):
    # CPU timing for small prompts. Discovery rechecks the exact pinned bytes on each rerun.
    torch.set_num_threads(1)
    return lab.load_model(run)


@contextmanager
def report_section(source):
    try:
        yield
    except DATA_ERRORS as error:
        st.warning(f"Unavailable or invalid report ({source}).")
        st.text(str(error))


def select_model(*, show_label=False):
    available, problems = lab.discover()
    if problems:
        with st.expander(f"{len(problems)} unavailable checkpoints", expanded=not available):
            for run, detail in problems.items():
                st.text(f"{run} · {detail}")
            st.caption("Restore the reviewed best.pt and tokenizer.json files. See README.md.")
    if not available:
        st.stop()
    current = st.session_state.get("selected")
    index = available.index(current) if current in available else 0
    run = st.selectbox("Model", available, index=index, format_func=lambda r: lab.MODELS[r].name,
                       key="model", label_visibility="visible" if show_label else "collapsed")
    st.session_state.selected = run
    return cached_model(run)


def model_card():
    with st.container(border=True, key="modelcard"):
        st.html(views.heading("Model", "best.pt"))
        bundle = select_model()
        info = bundle.identity
        st.caption(f'{lab.DOMAINS[info["dataset"]]} · {info["architecture"].title()} · '
                   f'{info["tokenizer"].upper()}')
        if info["dataset"] == "lovecraft":
            st.caption("Historical text and generated passages may contain prejudicial language.")
        items = [("Parameters", f'{info["parameters"]:,}'),
                 ("Context", f'{info["model_config"]["context_length"]} tokens'),
                 ("Vocabulary", info["model_config"]["vocab_size"]),
                 ("Training step", f'{info["completed_steps"]:,}')]
        with report_section("run summary"):
            items.append(("Sampled val. loss", f"{reports.best_loss(info):.4f}"))
        if info["run_id"].startswith(("phase6", "phase8")):
            with report_section("held-out validation"):
                items.append(("Val. bits / byte", f"{reports.aligned_bpb(info):.4f}"))
        st.html(views.stats(items))
    return bundle


def filters(greedy=False):
    temp = st.slider("Temperature", 0.05, 2.0, 0.8, 0.05, disabled=greedy)
    k = st.slider("Top-k", 0, 64, 20, disabled=greedy, help="Set to 0 to keep every rank.")
    p = st.slider("Top-p", 0.05, 1.0, 1.0, 0.05, disabled=greedy)
    return lab.Sampling(0) if greedy else lab.policy(temp, k, p)


def preset(key, text):
    st.session_state[key] = text


def generate():
    main, controls = st.columns([1.9, 1], gap="medium")
    with controls:
        bundle = model_card()
        with st.container(border=True, key="sampling"):
            st.html(views.heading("Decoding"))
            greedy = st.toggle("Greedy decoding")
            settings = filters(greedy)
            count = st.slider("Max new tokens", 1, lab.MAX_NEW, 128)
            seed = st.number_input("Random seed", 0, 2**32 - 1, 42, disabled=greedy)
            cache = st.toggle("KV-cache", True)
    with main:
        with st.container(border=True, key="composer"):
            dataset = bundle.identity["dataset"]
            choices = lab.presets(dataset)
            st.html(views.heading("Prompt", lab.DOMAINS[dataset]))
            key = f"prompt_{dataset}"
            if key not in st.session_state:
                st.session_state[key] = choices[0]
            prompt = st.text_area("Prompt", key=key, height=112, max_chars=2048,
                                  label_visibility="collapsed")
            with st.container(horizontal=True, vertical_alignment="center", key="presets"):
                st.caption("Presets", width="content")
                for example in choices:
                    st.button(example, on_click=preset, args=(key, example))
            clicked = st.button("Generate", type="primary", icon=":material/play_arrow:", width="stretch")
        run = bundle.identity["run_id"]
        request = (run, prompt, count, settings, seed, cache)
        if clicked or "last" not in st.session_state:
            st.session_state.last = None
            with st.spinner("Generating on CPU…"):
                result = lab.complete(bundle, prompt, count, settings, seed, cache)
                st.session_state.last = request, result
        previous = st.session_state.last
        if previous is None or previous[0][0] != run:
            st.caption("Select Generate to run this model.")
            return
        previous_request, result = previous
        with st.container(border=True, key="result"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(views.heading("Continuation"))
                st.download_button("Download", (result.prompt + result.continuation).encode("utf-8"),
                                   "nanollm.txt", "text/plain", icon=":material/download:",
                                   on_click="ignore", type="tertiary")
            if previous_request != request:
                st.caption("Previous result · Select Generate to apply your changes.")
            if result.truncated_prompt_tokens:
                st.caption(f"Context window omitted {result.truncated_prompt_tokens} leading prompt tokens.")
            st.html(views.passage(result))
            st.html(views.stats([("New tokens", len(result.generated_ids)),
                                 ("Duration", f"{result.duration_seconds:.3f} s"),
                                 ("Tokens / sec", f"{result.tokens_per_second:.1f}"),
                                 ("Cache rebuilds", result.cache_rebuilds if result.settings["use_cache"] else "Off")]))
            st.caption("The original prompt is teal. The continuation is shown exactly as decoded.")


def tokens():
    if lab.discover()[0]:
        bundle = select_model(show_label=True)
        dataset = bundle.identity["dataset"]
        active = bundle.tokenizer
    else:
        dataset = st.selectbox("Dataset without weights", list(lab.DOMAINS),
                               format_func=lab.DOMAINS.get)
        active = None
    default = lab.presets(dataset)[-1]
    text = st.text_area("Input text", default, max_chars=512, key=f"tokens_{dataset}")
    size = len(text.encode())
    kinds = ("character", "bpe") if dataset == "tinyshakespeare" else ("bpe",)
    bpe = None
    for panel, kind in zip(st.columns(len(kinds)), kinds):
        with panel, st.container(border=True):
            name = "Byte-level BPE" if kind == "bpe" else "Character"
            selected = active is not None and active.kind == kind
            st.html(views.heading(name, "Selected model" if selected else lab.DOMAINS[dataset]))
            try:
                tok = active if selected else lab.load_tokenizer(kind, dataset=dataset)
                if kind == "bpe":
                    bpe = tok
                st.caption(f"Vocabulary · {tok.vocab_size} tokens")
                ids = tok.encode(text)
                st.html(views.stats([("Tokens", len(ids)), ("UTF-8 bytes", size),
                                     ("Bytes / token", f"{size / len(ids):.3f}" if ids else "Undefined")]))
                if ids:
                    st.html(views.segments(tok, ids))
            except DATA_ERRORS as error:
                st.text(str(error))
    st.caption("Token IDs appear below each segment. ␣ space · ↵ newline · ⇥ tab · "
               "hex escapes represent incomplete UTF-8 bytes. Only BPE supports arbitrary Unicode.")
    if bpe is None:
        return
    with st.container(border=True):
        st.html(views.heading("BPE merge rules", "In learned order"))
        tok = bpe
        rule = st.number_input("Rule number", 1, len(tok.merges), 1)
        left, right = tok.merges[rule - 1]
        cells = [f"{i} · {lab.label(tok, i)}" for i in (left, right, 255 + rule)]
        st.html(views.table(["Left ID · bytes", "Right ID · bytes", "Merged ID · bytes"], [cells]))


def diagnostics(is_attention):
    with st.container(border=True):
        model_col, text_col = st.columns([1, 2])
        with model_col:
            bundle = select_model(show_label=True)
        with text_col:
            dataset = bundle.identity["dataset"]
            default = lab.presets(dataset)[0]
            if dataset == "tinyshakespeare" and is_attention:
                default = "To be, or not to be"
            prompt = st.text_input("Input text", default, max_chars=512,
                                   key=f"diagnostic_{dataset}_{is_attention}")
        if is_attention:
            config = bundle.model.config
            a, b = st.columns(2)
            layer = a.selectbox("Decoder layer", range(1, config.n_layers + 1))
            head = b.selectbox("Attention head", range(1, config.n_heads + 1))
        else:
            with st.container(horizontal=True):
                settings = filters()
    if is_attention:
        st.caption(f"At most {lab.MAX_ATTENTION} tokens · Rows are queries, columns are keys. "
                   "A cross masks a future key. Brighter cells carry more weight.")
        ids, matrix = lab.attention(bundle, prompt, layer - 1, head - 1)
        with st.container(border=True):
            st.html(views.heading(f"Layer {layer} · Head {head}", f"{len(ids)} × {len(ids)}"))
            st.html(views.heatmap(bundle.tokenizer, ids, matrix))
        st.caption("Labels show position and token. Values are attention probabilities rounded to three "
                   "decimals. Attention alone cannot explain a model decision.")
    else:
        scores = lab.distributions(bundle, prompt, settings)
        for col, name, values in zip(st.columns(3), ("Original model", "Temperature", "Top-k then top-p"), scores):
            with col, st.container(border=True):
                st.html(views.heading(name))
                st.html(views.ranking(bundle.tokenizer, values))
        st.caption("Up to ten positive probabilities per stage. Bars span 0–100%. "
                   "Next-token likelihood does not establish factual accuracy.")


def research():
    st.caption("One training seed · Small models · No independent test corpus · CUDA unverified · "
               "Training and compute budgets differ across configurations.")
    with st.container(border=True):
        st.html(views.heading("Loss by training step", "Cross-entropy · nats / token"))
        run = st.selectbox("Recorded run", [r for r in lab.MODELS if r.startswith(("phase6", "phase8"))],
                           format_func=lambda r: lab.MODELS[r].name)
        with report_section(f"runs/{run}/metrics.csv"):
            st.line_chart(reports.losses(run), x="Step", y="Loss", color="Split", height=285)
    st.caption("Each domain has its own tokenizer and validation set. "
               "Loss and perplexity cannot rank models across these datasets.")
    for run, spec in lab.MODELS.items():
        if not run.startswith("phase8"):
            continue
        with st.container(border=True), report_section(run):
            st.html(views.heading(spec.name, lab.DOMAINS[spec.dataset]))
            data = reports.domain_summary(run)
            st.caption(f'{data["status"]} · {data["steps"]:,} updates · {data["tokens"]:,} training tokens')
            st.html(views.stats([("Best step", data["best_step"]),
                                 ("Best held-out BPB", f'{data["bpb"]:.4f}'),
                                 ("Final sampled loss", f'{data["loss"]:.4f}'),
                                 ("Train tokens / s", f'{data["rate"]:,.0f}')]))
    st.subheader("Tiny Shakespeare · Phase 6")
    with st.container(border=True):
        st.html(views.heading("Architecture comparison", "Final checkpoints"))
        with report_section("validation.json and run summaries"):
            st.html(views.table(["Model", "Parameters", "Steps", "Bits / byte", "Train tokens / s"],
                                reports.comparison()))
        st.caption("Aligned validation bytes. Compare bits per byte across tokenizers. "
                   "Per-token losses have different units across vocabularies.")
    with st.container(border=True):
        st.html(views.heading("Tokenizer efficiency"))
        with report_section("accounting.json"):
            st.html(views.table(["Tokenizer", "Split", "Bytes", "Tokens", "Bytes / token"], reports.efficiency()))
    with st.container(border=True):
        st.html(views.heading("KV-cache throughput", "CPU · generated tokens / second"))
        for name in ("baseline", "modern", "nano-bpe"):
            with report_section(f"inference-{name}.json"):
                st.html(views.table(["Model", "New tokens", "Uncached", "Cached"], reports.benchmarks(name)))
        st.caption("The cache rebuilds after the context fills. Longer generations can lose the speed benefit.")
    with st.container(border=True), report_section("test record"):
        status = reports.test_status()
        st.html(views.heading("Recorded test suite", f'{status["passed"]} passed'))
        st.text(f'{status["recorded"]} · Python {status["python"]} · PyTorch {status["torch"]} · '
                f'Streamlit {status["streamlit"]}\n{status["command"]}')
        st.caption(f'Snapshot from results/{status["source"]}. Opening this view does not run tests.')


st.html(views.masthead())
icons = dict(zip(PAGES, ICONS))
page = st.radio("Workspace", list(PAGES), horizontal=True, label_visibility="collapsed", key="nav", width="stretch",
                format_func=lambda name: f":material/{icons[name]}: {name}")
st.html(views.hero(*PAGES[page]))
try:
    if page == "Generate":
        generate()
    elif page == "Tokens":
        tokens()
    elif page == "Research":
        research()
    else:
        diagnostics(page == "Attention")
except DATA_ERRORS as error:
    st.error("Unable to display this selection.")
    st.text(str(error))
