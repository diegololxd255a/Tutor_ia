import streamlit as st

COLUMNS_PER_ROW = 6

PALETTE = {
    "Básico": [
        ("a/b", r"\frac{a}{b}"),
        ("xⁿ", r"x^{n}"),
        ("xₙ", r"x_{n}"),
        ("√", r"\sqrt{x}"),
        ("ⁿ√", r"\sqrt[n]{x}"),
        ("±", r"\pm"),
        ("≠", r"\neq"),
        ("≤", r"\leq"),
        ("≥", r"\geq"),
        ("≈", r"\approx"),
        ("∞", r"\infty"),
        ("·", r"\cdot"),
        ("( )", r"\left( \right)"),
        ("|x|", r"\left| x \right|"),
        ("eˣ", r"e^{x}"),
        ("ln", r"\ln(x)"),
        ("sen", r"\sin(x)"),
        ("cos", r"\cos(x)"),
    ],
    "Cálculo": [
        ("dy/dx", r"\frac{dy}{dx}"),
        ("d²y/dx²", r"\frac{d^{2}y}{dx^{2}}"),
        ("∂f/∂x", r"\frac{\partial f}{\partial x}"),
        ("y′", r"y'"),
        ("y″", r"y''"),
        ("∫", r"\int f(x)\,dx"),
        ("∫ₐᵇ", r"\int_{a}^{b} f(x)\,dx"),
        ("Σ", r"\sum_{n=0}^{\infty} a_{n}"),
        ("lím", r"\lim_{x \to a} f(x)"),
        ("∇", r"\nabla"),
    ],
    "EDO": [
        ("Lineal 1er orden", r"y' + P(x)\,y = Q(x)"),
        ("Lineal 2º orden", r"a\,y'' + b\,y' + c\,y = 0"),
        ("Separables", r"\frac{dy}{dx} = g(x)\,h(y)"),
        ("Factor integrante", r"\mu(x) = e^{\int P(x)\,dx}"),
        ("Ec. característica", r"a\,r^{2} + b\,r + c = 0"),
        ("Bernoulli", r"y' + P(x)\,y = Q(x)\,y^{n}"),
        ("Laplace", r"\mathcal{L}\{f(t)\} = \int_{0}^{\infty} e^{-st} f(t)\,dt"),
        ("PVI", r"y(x_{0}) = y_{0}"),
        ("Solución general", r"y = C_{1} y_{1}(x) + C_{2} y_{2}(x)"),
        ("Wronskiano", r"W(y_{1}, y_{2}) = y_{1} y_{2}' - y_{1}' y_{2}"),
    ],
    "Griegas": [
        ("α", r"\alpha"),
        ("β", r"\beta"),
        ("γ", r"\gamma"),
        ("δ", r"\delta"),
        ("ε", r"\varepsilon"),
        ("θ", r"\theta"),
        ("λ", r"\lambda"),
        ("μ", r"\mu"),
        ("π", r"\pi"),
        ("σ", r"\sigma"),
        ("φ", r"\varphi"),
        ("ω", r"\omega"),
        ("Δ", r"\Delta"),
        ("Σ", r"\Sigma"),
        ("Ω", r"\Omega"),
    ],
    "Matrices": [
        ("2×2", r"\begin{pmatrix} a & b \\ c & d \end{pmatrix}"),
        ("Sistema", r"\begin{cases} x + y = 1 \\ x - y = 0 \end{cases}"),
        ("det", r"\det(A)"),
        ("Aᵀ", r"A^{T}"),
        ("A⁻¹", r"A^{-1}"),
        ("Vector", r"\begin{pmatrix} x \\ y \end{pmatrix}"),
    ],
}


def _append_snippet(snippet: str) -> None:
    current = st.session_state.get("formula_draft", "")
    separator = " " if current and not current.endswith(" ") else ""
    st.session_state.formula_draft = f"{current}{separator}{snippet}"


def _clear_draft() -> None:
    st.session_state.formula_draft = ""


def _send_draft() -> None:
    draft = st.session_state.get("formula_draft", "").strip()
    if not draft:
        return
    note = st.session_state.get("formula_note", "").strip()
    st.session_state.pending_message = f"{note}\n\n$${draft}$$" if note else f"$${draft}$$"
    st.session_state.formula_draft = ""
    st.session_state.formula_note = ""


def render_formula_editor() -> None:
    with st.expander("🧮 Editor de fórmulas"):
        tabs = st.tabs(list(PALETTE))
        for tab, (category, items) in zip(tabs, PALETTE.items()):
            with tab:
                for start in range(0, len(items), COLUMNS_PER_ROW):
                    row = items[start:start + COLUMNS_PER_ROW]
                    columns = st.columns(COLUMNS_PER_ROW)
                    for offset, (column, (label, snippet)) in enumerate(zip(columns, row)):
                        column.button(
                            label,
                            key=f"snippet_{category}_{start + offset}",
                            on_click=_append_snippet,
                            args=(snippet,),
                            use_container_width=True,
                        )

        st.text_area(
            "Fórmula en LaTeX (puedes editarla a mano)",
            key="formula_draft",
            height=100,
            placeholder=r"Ej.: y'' + 4y = 0",
        )

        draft = st.session_state.get("formula_draft", "").strip()
        if draft:
            st.latex(draft)
            st.code(f"${draft}$", language="latex")

        st.text_input("Comentario para el tutor (opcional)", key="formula_note")

        send_column, clear_column = st.columns(2)
        send_column.button("Enviar al tutor", on_click=_send_draft, type="primary", use_container_width=True)
        clear_column.button("Borrar fórmula", on_click=_clear_draft, use_container_width=True)