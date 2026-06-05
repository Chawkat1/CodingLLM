"""
Manim animation explaining the Spring Boot LLM project pipeline.
Run with:
    manim -pql project_explainer.py ProjectExplainer   # low quality preview
    manim -pqh project_explainer.py ProjectExplainer   # high quality 1080p
"""

from manim import *

BRAND_BLUE   = "#4A90D9"
BRAND_GREEN  = "#27AE60"
BRAND_ORANGE = "#E67E22"
BRAND_RED    = "#E74C3C"
BRAND_PURPLE = "#8E44AD"
BRAND_YELLOW = "#F1C40F"
DARK_BG      = "#0D1117"
PANEL_BG     = "#161B22"
TEXT_MAIN    = "#E6EDF3"
TEXT_DIM     = "#8B949E"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def panel(width, height, color=PANEL_BG, radius=0.18):
    return RoundedRectangle(
        width=width, height=height,
        corner_radius=radius,
        fill_color=color, fill_opacity=1,
        stroke_color=color, stroke_width=0,
    )


def label(text, size=22, color=TEXT_MAIN, bold=False):
    weight = BOLD if bold else NORMAL
    return Text(text, font="Consolas", font_size=size, color=color, weight=weight)


def badge(text, bg=BRAND_BLUE, fg=WHITE, size=18):
    t = Text(text, font="Consolas", font_size=size, color=fg, weight=BOLD)
    box = SurroundingRectangle(
        t, corner_radius=0.12,
        fill_color=bg, fill_opacity=1,
        stroke_color=bg, buff=0.12,
    )
    return VGroup(box, t)


def make_arrow(start, end, color=TEXT_DIM):
    return Arrow(
        start, end,
        buff=0.1, color=color,
        stroke_width=2.5, max_tip_length_to_length_ratio=0.15,
    )


# ---------------------------------------------------------------------------
# Main scene — all sections as methods
# ---------------------------------------------------------------------------

class ProjectExplainer(Scene):

    def construct(self):
        self.camera.background_color = DARK_BG
        self.section_title()
        self.clear(); self.wait(0.1)
        self.section_overview()
        self.clear(); self.wait(0.1)
        self.section_data()
        self.clear(); self.wait(0.1)
        self.section_training()
        self.clear(); self.wait(0.1)
        self.section_export()
        self.clear(); self.wait(0.1)
        self.section_agent()
        self.clear(); self.wait(0.1)
        self.section_summary()

    # -----------------------------------------------------------------------
    # 1 — Title
    # -----------------------------------------------------------------------
    def section_title(self):
        title = Text(
            "SpringBoot Coder",
            font="Consolas", font_size=62,
            color=BRAND_BLUE, weight=BOLD,
        )
        sub = Text(
            "Fine-tuning a local AI coding assistant from scratch",
            font="Consolas", font_size=24, color=TEXT_DIM,
        )
        sub.next_to(title, DOWN, buff=0.4)

        line = Line(LEFT * 5, RIGHT * 5, color=BRAND_BLUE, stroke_width=1.5)
        line.next_to(sub, DOWN, buff=0.5)

        pills = VGroup(
            badge("Qwen2.5-Coder-3B", BRAND_PURPLE),
            badge("QDoRA / NF4",       BRAND_ORANGE),
            badge("Ollama",            BRAND_GREEN),
            badge("RTX 5080",          BRAND_RED),
        ).arrange(RIGHT, buff=0.4)
        pills.next_to(line, DOWN, buff=0.4)

        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(sub, shift=UP * 0.2))
        self.play(Create(line))
        self.play(LaggedStartMap(FadeIn, pills, shift=UP * 0.3, lag_ratio=0.2))
        self.wait(2)

    # -----------------------------------------------------------------------
    # 2 — Big-picture overview
    # -----------------------------------------------------------------------
    def section_overview(self):
        heading = label("End-to-end pipeline", size=32, bold=True)
        heading.to_edge(UP, buff=0.4)
        self.play(Write(heading))

        stages = [
            ("1  DATA",     "3 sources\n82 k rows",     BRAND_BLUE),
            ("2  AUGMENT",  "OpenCode\n+dedup",          BRAND_PURPLE),
            ("3  TRAIN",    "QDoRA\nNF4 4-bit",          BRAND_ORANGE),
            ("4  EXPORT",   "GGUF Q4\n→ Ollama",         BRAND_GREEN),
            ("5  AGENT",    "Terminal\nREPL + RAG",       BRAND_RED),
        ]

        boxes = VGroup()
        for title_txt, body_txt, col in stages:
            p = panel(2.1, 1.9)
            t = label(title_txt, size=19, bold=True, color=col)
            b = label(body_txt,  size=15, color=TEXT_DIM)
            t.move_to(p.get_center() + UP * 0.3)
            b.next_to(t, DOWN, buff=0.18)
            boxes.add(VGroup(p, t, b))

        boxes.arrange(RIGHT, buff=0.55)
        boxes.next_to(heading, DOWN, buff=0.6)

        arrows = VGroup(*[
            make_arrow(boxes[i][0].get_right(), boxes[i + 1][0].get_left())
            for i in range(len(boxes) - 1)
        ])

        self.play(LaggedStartMap(FadeIn, boxes, shift=UP * 0.3, lag_ratio=0.25))
        self.play(AnimationGroup(*[Create(a) for a in arrows], lag_ratio=0.2))
        self.wait(2.5)

    # -----------------------------------------------------------------------
    # 3 — Data pipeline
    # -----------------------------------------------------------------------
    def section_data(self):
        heading = label("Stage 1 & 2 — Data Pipeline", size=30, bold=True, color=BRAND_BLUE)
        heading.to_edge(UP, buff=0.4)
        self.play(Write(heading))

        sources = [
            ("Fuleee/springboot\n81 k rows (translated)",  BRAND_BLUE),
            ("VBS2004/Springboot\n1.5 k rows (cleaned)",   BRAND_BLUE),
            ("NVIDIA OpenCodeInstruct\n5 M rows filtered",  BRAND_PURPLE),
        ]
        src_boxes = VGroup()
        for txt, col in sources:
            p = panel(3.2, 1.3)
            t = label(txt, size=16, color=col)
            t.move_to(p)
            src_boxes.add(VGroup(p, t))
        src_boxes.arrange(DOWN, buff=0.35)
        src_boxes.to_edge(LEFT, buff=0.7).shift(DOWN * 0.3)

        steps = VGroup(
            badge("Translate (ZH→EN)",     BRAND_BLUE),
            badge("Fix malformed prompts",  BRAND_BLUE),
            badge("Keyword filter (Java)",  BRAND_PURPLE),
            badge("Decontaminate 10-gram",  BRAND_RED),
            badge("MinHash dedup 85 %",     BRAND_ORANGE),
        ).arrange(DOWN, buff=0.28, aligned_edge=LEFT)
        steps.move_to(ORIGIN)

        out_p = panel(2.8, 1.1, color=PANEL_BG)
        out_t = label("final_augmented_dataset.jsonl\n~82 k+ clean rows", size=15, color=BRAND_GREEN)
        out_t.move_to(out_p)
        out = VGroup(out_p, out_t)
        out.to_edge(RIGHT, buff=0.7)

        a1 = make_arrow(src_boxes.get_right(), steps.get_left())
        a2 = make_arrow(steps.get_right(),     out.get_left())

        self.play(LaggedStartMap(FadeIn, src_boxes, lag_ratio=0.3))
        self.play(Create(a1))
        self.play(LaggedStartMap(FadeIn, steps, shift=RIGHT * 0.2, lag_ratio=0.2))
        self.play(Create(a2))
        self.play(FadeIn(out, shift=LEFT * 0.2))
        self.wait(2.5)

    # -----------------------------------------------------------------------
    # 4 — Training
    # -----------------------------------------------------------------------
    def section_training(self):
        heading = label("Stage 3 — Training (QDoRA)", size=30, bold=True, color=BRAND_ORANGE)
        heading.to_edge(UP, buff=0.4)
        self.play(Write(heading))

        bm_p = panel(2.8, 1.2)
        bm_t = label("Qwen2.5-Coder-3B\n(base model, frozen)", size=16, color=BRAND_BLUE)
        bm_t.move_to(bm_p)
        bm = VGroup(bm_p, bm_t)
        bm.to_edge(LEFT, buff=1.0).shift(UP * 0.5)

        ad_p = panel(2.6, 2.8)
        ad_items = VGroup(
            label("QDoRA adapters",     size=17, bold=True, color=BRAND_ORANGE),
            label("r=16  α=32",         size=15, color=TEXT_DIM),
            label("all-linear targets", size=15, color=TEXT_DIM),
            label("NF4 4-bit quant",    size=15, color=TEXT_DIM),
            label("SEQ_LEN=2048",       size=15, color=TEXT_DIM),
            label("batch=4, grad×4",    size=15, color=TEXT_DIM),
        ).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        ad_items.move_to(ad_p).shift(LEFT * 0.05)
        adapter = VGroup(ad_p, ad_items)
        adapter.move_to(ORIGIN).shift(UP * 0.5)

        gpu = badge("RTX 5080  16 GB VRAM", BRAND_RED)
        gpu.next_to(adapter, DOWN, buff=0.5)

        out_p = panel(2.8, 1.2)
        out_t = label("springboot-coder\n(fine-tuned weights)", size=16, color=BRAND_GREEN)
        out_t.move_to(out_p)
        out = VGroup(out_p, out_t)
        out.to_edge(RIGHT, buff=1.0).shift(UP * 0.5)

        a1 = make_arrow(bm.get_right(),      adapter.get_left())
        a2 = make_arrow(adapter.get_right(), out.get_left())

        self.play(FadeIn(bm, shift=RIGHT * 0.3))
        self.play(Create(a1))
        self.play(FadeIn(adapter))
        self.play(FadeIn(gpu, shift=UP * 0.2))
        self.play(Create(a2))
        self.play(FadeIn(out, shift=LEFT * 0.3))
        self.wait(2.5)

    # -----------------------------------------------------------------------
    # 5 — Export
    # -----------------------------------------------------------------------
    def section_export(self):
        heading = label("Stage 4 — Export to Ollama", size=30, bold=True, color=BRAND_GREEN)
        heading.to_edge(UP, buff=0.4)
        self.play(Write(heading))

        steps = [
            ("Merge adapters\ninto base model",   BRAND_ORANGE),
            ("Cast to bf16\nfull precision",       BRAND_BLUE),
            ("llama.cpp convert\n→ GGUF format",   BRAND_PURPLE),
            ("Quantize Q4_K_M\n~1.7 GB file",      BRAND_RED),
            ("Write Modelfile\nollama create",      BRAND_GREEN),
        ]
        boxes = VGroup()
        for txt, col in steps:
            p = panel(2.3, 1.4)
            t = label(txt, size=16, color=col)
            t.move_to(p)
            boxes.add(VGroup(p, t))
        boxes.arrange(RIGHT, buff=0.5)
        boxes.next_to(heading, DOWN, buff=0.8)

        arrows = VGroup(*[
            make_arrow(boxes[i].get_right(), boxes[i + 1].get_left())
            for i in range(len(boxes) - 1)
        ])

        note = label("ollama run springboot-coder", size=20, color=BRAND_GREEN)
        note_box = SurroundingRectangle(
            note, corner_radius=0.15,
            fill_color=PANEL_BG, fill_opacity=1,
            stroke_color=BRAND_GREEN, stroke_width=1.5, buff=0.18,
        )
        note_grp = VGroup(note_box, note)
        note_grp.next_to(boxes, DOWN, buff=0.7)

        self.play(LaggedStartMap(FadeIn, boxes, shift=UP * 0.3, lag_ratio=0.2))
        self.play(AnimationGroup(*[Create(a) for a in arrows], lag_ratio=0.2))
        self.play(FadeIn(note_grp, shift=UP * 0.2))
        self.wait(2.5)

    # -----------------------------------------------------------------------
    # 6 — Agent
    # -----------------------------------------------------------------------
    def section_agent(self):
        heading = label("Stage 5 — Terminal Agent", size=30, bold=True, color=BRAND_RED)
        heading.to_edge(UP, buff=0.4)
        self.play(Write(heading))

        user_p = panel(2.2, 0.9)
        user_t = label("User\nprompt", size=16, color=TEXT_MAIN)
        user_t.move_to(user_p)
        user = VGroup(user_p, user_t)
        user.to_edge(LEFT, buff=0.6).shift(UP * 1.2)

        rag_p = panel(2.4, 1.6)
        rag_t = label("RAG Layer\nJina embeddings\nFAISS + BM25", size=15, color=BRAND_PURPLE)
        rag_t.move_to(rag_p)
        rag = VGroup(rag_p, rag_t)
        rag.to_edge(LEFT, buff=0.6).shift(DOWN * 1.2)

        ctx_p = panel(3.0, 2.8)
        ctx_items = VGroup(
            label("Context  4096 tok",   size=16, bold=True, color=BRAND_ORANGE),
            label("tool defs  ~400 tok", size=14, color=TEXT_DIM),
            label("RAG       0–512 tok", size=14, color=TEXT_DIM),
            label("history  ~2000 tok",  size=14, color=TEXT_DIM),
            label("gen       ~500 tok",  size=14, color=TEXT_DIM),
            label("last 3 turns kept",   size=14, color=TEXT_DIM),
        ).arrange(DOWN, buff=0.17, aligned_edge=LEFT)
        ctx_items.move_to(ORIGIN).shift(LEFT * 0.1)
        ctx = VGroup(ctx_p, ctx_items)

        model_p = panel(2.5, 1.0)
        model_t = label("springboot-coder\nOllama :11434", size=16, color=BRAND_GREEN)
        model_t.move_to(model_p)
        model = VGroup(model_p, model_t)
        model.to_edge(RIGHT, buff=0.6).shift(UP * 1.2)

        tool_p = panel(2.5, 2.0)
        tool_items = VGroup(
            label("Tools",                size=16, bold=True, color=BRAND_BLUE),
            label("FileRead / FileEdit",  size=14, color=TEXT_DIM),
            label("BashTool (blocklist)", size=14, color=BRAND_RED),
            label("ListFiles / Grep",     size=14, color=TEXT_DIM),
        ).arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        tool_items.move_to(tool_p)
        tools = VGroup(tool_p, tool_items)
        tools.to_edge(RIGHT, buff=0.6).shift(DOWN * 1.3)

        limits = VGroup(
            badge("15 turns max",      BRAND_RED,    size=14),
            badge("3 tool calls/turn", BRAND_ORANGE, size=14),
            badge("50 total calls",    BRAND_ORANGE, size=14),
        ).arrange(DOWN, buff=0.2)
        limits.next_to(ctx, DOWN, buff=0.4)

        a_u2c = make_arrow(user.get_right(),  ctx.get_left() + UP * 0.6)
        a_r2c = make_arrow(rag.get_right(),   ctx.get_left() + DOWN * 0.6)
        a_c2m = make_arrow(ctx.get_right(),   model.get_left())
        a_c2t = make_arrow(ctx.get_right(),   tools.get_left() + UP * 0.2)
        a_m2c = Arrow(
            model.get_bottom(), ctx.get_right() + UP * 0.5,
            buff=0.1, color=BRAND_GREEN,
            stroke_width=2, max_tip_length_to_length_ratio=0.15,
        )

        self.play(FadeIn(user), FadeIn(rag))
        self.play(FadeIn(ctx))
        self.play(Create(a_u2c), Create(a_r2c))
        self.play(FadeIn(model), FadeIn(tools))
        self.play(Create(a_c2m), Create(a_c2t))
        self.play(Create(a_m2c))
        self.play(LaggedStartMap(FadeIn, limits, lag_ratio=0.25))
        self.wait(3)

    # -----------------------------------------------------------------------
    # 7 — Summary
    # -----------------------------------------------------------------------
    def section_summary(self):
        title = label("What we built", size=38, bold=True, color=BRAND_BLUE)
        title.to_edge(UP, buff=0.5)
        self.play(Write(title))

        bullets = [
            ("Dataset",  "82 k+ Spring Boot examples, deduped & clean",          BRAND_BLUE),
            ("Training", "QDoRA on Qwen2.5-Coder-3B, NF4 on RTX 5080",           BRAND_ORANGE),
            ("Export",   "GGUF Q4_K_M → served locally via Ollama",               BRAND_GREEN),
            ("Agent",    "REPL + RAG + 5 tools, 4096-tok context budget",         BRAND_RED),
            ("Next",     "Add Glaive tool-call data → retrain for better tools",  BRAND_YELLOW),
        ]

        rows = VGroup()
        for key, val, col in bullets:
            k = label(f"{key:<10}", size=22, bold=True, color=col)
            v = label(val, size=20, color=TEXT_MAIN)
            v.next_to(k, RIGHT, buff=0.3)
            rows.add(VGroup(k, v))

        rows.arrange(DOWN, buff=0.38, aligned_edge=LEFT)
        rows.next_to(title, DOWN, buff=0.5)
        rows.to_edge(LEFT, buff=1.0)

        self.play(LaggedStartMap(FadeIn, rows, shift=UP * 0.2, lag_ratio=0.3))
        self.wait(3)
