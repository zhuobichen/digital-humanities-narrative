"""Streamlit 入口（app.py）把作品名传给流水线的回归测试。

app.py 是脚本式的（import 即执行，且本机没装 streamlit），所以这里用一个最小假
streamlit 模块把它整页跑起来：控件返回默认值或测试指定的值，`st.button` 决定
是否模拟「点了开始分析」，pyecharts / components 也一并挡掉；pipeline 全程 mock，
不加载模型、不联网、不调 API。
"""
import importlib
import sys
from types import ModuleType
from unittest.mock import MagicMock

from src.base.character_dict import DICT_MAP


class _State(dict):
    """st.session_state：既支持 st.session_state["k"]，也支持 st.session_state.k。"""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


class FakeStreamlit(ModuleType):
    """只实现 app.py 用到的那些 Streamlit API。"""

    def __init__(self, *, clicked, text_value=None, selectbox_choice=None,
                 selectbox_index=None):
        super().__init__("streamlit")
        self.clicked = clicked
        self.text_value = text_value
        self.selectbox_choice = selectbox_choice
        self.selectbox_index = selectbox_index
        self.hidden = ""          # 最近一次 st.markdown / st.error 的文案
        self.session_state = _State()

    # --- 输入控件：默认返回页面给的默认值 ---
    def radio(self, label, options, index=0, **kwargs):
        return list(options)[index]

    def selectbox(self, label, options, index=0, **kwargs):
        if self.selectbox_choice is not None:
            return self.selectbox_choice
        if self.selectbox_index is not None:
            return list(options)[self.selectbox_index]
        return list(options)[index]

    def checkbox(self, label, value=False, **kwargs):
        return value

    def text_area(self, label, value="", **kwargs):
        return self.text_value if self.text_value is not None else value

    def text_input(self, label, value="", **kwargs):
        return self.text_value if self.text_value is not None else value

    def button(self, *args, **kwargs):
        return self.clicked

    # --- 布局：返回可用的上下文管理器 ---
    @property
    def sidebar(self):
        return MagicMock()

    def spinner(self, *args, **kwargs):
        return MagicMock()

    def tabs(self, labels):
        return [MagicMock() for _ in labels]

    def columns(self, spec):
        count = len(spec) if isinstance(spec, (list, tuple)) else spec
        return [MagicMock() for _ in range(count)]

    def expander(self, *args, **kwargs):
        return MagicMock()

    def container(self, *args, **kwargs):
        return MagicMock()

    # --- 展示类 API：记录 last 文案，其余空实现 ---
    def markdown(self, body="", **kwargs):
        self.hidden = body

    def error(self, body="", **kwargs):
        self.hidden = body

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *args, **kwargs: None


def _import_app(monkeypatch, **kwargs):
    """注入假 streamlit / pyecharts 后 import app（每次都是新执行一遍页面脚本）。"""
    fake = FakeStreamlit(**kwargs)
    # `import streamlit.components.v1 as components` 会沿属性链找 v1，得把链补齐
    fake.components = MagicMock()
    fake.components.v1 = MagicMock()
    monkeypatch.setitem(sys.modules, "streamlit", fake)
    monkeypatch.setitem(sys.modules, "streamlit.components", fake.components)
    monkeypatch.setitem(sys.modules, "streamlit.components.v1", fake.components.v1)
    for name in ("pyecharts", "pyecharts.options", "pyecharts.charts"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.delitem(sys.modules, "app", raising=False)
    return importlib.import_module("app")


def _clicked_app(monkeypatch, text, selectbox_choice=None, selectbox_index=None):
    instance = MagicMock()
    instance.run.return_value = {}
    monkeypatch.setattr("src.pipeline.NarrativePipeline", lambda **kwargs: instance)
    app = _import_app(monkeypatch, clicked=True, text_value=text,
                      selectbox_choice=selectbox_choice,
                      selectbox_index=selectbox_index)
    return app, instance


def test_streamlit_entry_passes_default_book_to_pipeline(monkeypatch):
    """点「开始分析」后 pipeline.run 必须收到非空 book（原先 book 落成 "" ）。"""
    app, instance = _clicked_app(monkeypatch, "宝玉和黛玉在大观园里散步。\n宝钗也走了过来。")
    assert app.book == "hongloumeng"          # 页面默认解析出的作品名
    assert instance.run.call_args.args[0] == ["宝玉和黛玉在大观园里散步。", "宝钗也走了过来。"]
    assert instance.run.call_args.kwargs == {"book": "hongloumeng", "verbose": False}
    assert instance.run.call_args.kwargs["book"]  # 非空：RAG 来源不再是「未命名文本」


def test_streamlit_entry_forwards_selected_book(monkeypatch):
    """页面上改选别的作品名，同样原样传给 pipeline.run。"""
    app, instance = _clicked_app(monkeypatch, "路明非和楚子航。", selectbox_choice="龙族")
    assert app.book == "longzu"
    assert instance.run.call_args.kwargs["book"] == "longzu"


def test_streamlit_entry_can_still_run_without_book(monkeypatch):
    """「不指定」这一项保留旧行为：book="" → RAG 记为「未命名文本」。"""
    app, instance = _clicked_app(monkeypatch, "甲乙丙。", selectbox_index=-1)
    assert app.book == ""
    assert instance.run.call_args.kwargs["book"] == ""


def test_book_choices_stay_in_sync_with_character_dict(monkeypatch):
    app = _import_app(monkeypatch, clicked=False)
    assert set(app.BOOK_LABELS) == set(DICT_MAP)      # 每个词典都有页面可选的项
    assert app.BOOK_CHOICES[0] == app.BOOK_LABELS[app.DEFAULT_BOOK]
    assert app.resolve_book(app.BOOK_CHOICES[0]) == "hongloumeng"
    assert app.resolve_book(app.UNNAMED_BOOK_LABEL) == ""
