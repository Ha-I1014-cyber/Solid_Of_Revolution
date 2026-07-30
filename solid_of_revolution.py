"""
回転体ビジュアライザ

    python solid_of_revolution.py

依存: numpy, sympy, matplotlib
    pip install numpy sympy matplotlib
"""

import numpy as np
import sympy as sp
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.widgets import TextBox, RadioButtons, Slider

X = sp.Symbol("x")

N_U = 200   # 母線方向の分割数
N_V = 120   # 回転方向の分割数


def setup_font():
    """日本語フォントがあれば使う。無ければ英語ラベルにする"""
    candidates = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "Yu Gothic",
                  "Meiryo", "MS Gothic", "Noto Sans CJK JP", "Noto Sans JP",
                  "IPAexGothic", "IPAGothic", "TakaoGothic", "VL Gothic"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    return False


JP = setup_font()

L = {
    "axis_x": "x軸まわり" if JP else "about x-axis",
    "axis_y": "y軸まわり" if JP else "about y-axis",
    "angle": "回転角" if JP else "angle",
    "vol_num": "体積 (数値): %.6f" if JP else "volume (numeric): %.6f",
    "vol_exact": "体積 (解析): %s" if JP else "volume (exact): %s",
    "err_expr": "式を解釈できません: %s" if JP else "cannot parse: %s",
    "err_range": ("積分区間が不正です (a < b にしてください)"
                  if JP else "invalid interval (need a < b)"),
    "err_value": "値を計算できません: %s" if JP else "cannot evaluate: %s",
    "err_inf": ("x = %.4g で発散します" if JP
                else "diverges at x = %.4g"),
    "note_hole": ("x = %.4g は極限値 %.6g で補完" if JP
                  else "x = %.4g filled with limit %.6g"),
    "note_y": ("※ y軸まわりは a >= 0 を想定"
               if JP else "note: y-axis mode assumes a >= 0"),
}


def parse_expr(text):
    """文字列を sympy 式に変換して numpy 関数を返す"""
    expr = sp.sympify(text.replace("^", "**"), locals={"x": X})
    f = sp.lambdify(X, expr, "numpy")

    def raw_f(u):
        with np.errstate(all="ignore"):
            val = f(u)
        return np.broadcast_to(np.asarray(val, dtype=float), np.shape(u)).copy()

    return expr, Curve(expr, raw_f)


class Curve:
    """関数の値を返す。除去可能な特異点は sympy の極限で埋める"""

    MAX_HOLES = 8   # 極限を取る点数の上限

    def __init__(self, expr, raw_f):
        self.expr = expr
        self.raw_f = raw_f
        self.cache = {}       # 特異点 -> 極限値 (None は発散)
        self.filled = []      # 直近の評価で埋めた点

    def limit_at(self, x0):
        """x0 における極限。発散または判定不能なら None"""
        if x0 in self.cache:
            return self.cache[x0]
        val = None
        try:
            lim = sp.limit(self.expr, X, sp.Float(x0))
            if lim.is_finite:
                val = float(lim)
        except Exception:
            val = None
        self.cache[x0] = val
        return val

    def __call__(self, u):
        vals = self.raw_f(u)
        bad = ~np.isfinite(vals)
        self.filled = []
        if not bad.any():
            return vals
        holes = np.unique(np.asarray(u)[bad])
        if len(holes) > self.MAX_HOLES:
            raise Diverges(holes[0])
        for x0 in holes:
            lim = self.limit_at(float(x0))
            if lim is None:
                raise Diverges(float(x0))
            vals[np.asarray(u) == x0] = lim
            self.filled.append((float(x0), lim))
        return vals


class Diverges(Exception):
    """区間内に真の発散がある"""

    def __init__(self, x0):
        super().__init__(str(x0))
        self.x0 = x0


def make_surface(f, a, b, axis, theta_max):
    """回転体の表面座標を返す"""
    u = np.linspace(a, b, N_U)
    v = np.linspace(0.0, theta_max, N_V)
    U, V = np.meshgrid(u, v)
    FU = f(U)

    if axis == "x":
        # x軸まわり: (x, f(x)cos, f(x)sin)
        return U, FU * np.cos(V), FU * np.sin(V)
    else:
        # y軸まわり: (x cos, x sin, f(x))
        return U * np.cos(V), U * np.sin(V), FU


def volume(f, a, b, axis):
    """数値積分による体積"""
    u = np.linspace(a, b, 4001)
    fu = f(u)
    if axis == "x":
        return float(np.pi * np.trapezoid(fu ** 2, u))
    else:
        return float(2 * np.pi * np.trapezoid(np.abs(u) * fu, u))


def exact_volume(expr, a, b, axis):
    """sympy による解析解。求まらなければ None"""
    try:
        if axis == "x":
            val = sp.pi * sp.integrate(expr ** 2, (X, a, b))
        else:
            val = 2 * sp.pi * sp.integrate(X * expr, (X, a, b))
        val = sp.simplify(val)
        if val.has(sp.Integral) or not val.is_finite:
            return None
        return val
    except Exception:
        return None


class App:
    def __init__(self):
        self.text = "x**2"
        self.a = 0.0
        self.b = 2.0
        self.axis = "x"
        self.theta = 2 * np.pi

        self.fig = plt.figure(figsize=(11, 7))
        self.ax3d = self.fig.add_axes([0.30, 0.08, 0.68, 0.86], projection="3d")

        # --- 入力ウィジェット ---
        self.tb_f = TextBox(self.fig.add_axes([0.10, 0.86, 0.14, 0.05]),
                            "f(x) = ", initial=self.text)
        self.tb_a = TextBox(self.fig.add_axes([0.10, 0.78, 0.06, 0.05]),
                            "a = ", initial=str(self.a))
        self.tb_b = TextBox(self.fig.add_axes([0.19, 0.78, 0.06, 0.05]),
                            "b = ", initial=str(self.b))
        self.radio = RadioButtons(self.fig.add_axes([0.06, 0.62, 0.19, 0.12]),
                                  (L["axis_x"], L["axis_y"]))
        self.slider = Slider(self.fig.add_axes([0.06, 0.54, 0.19, 0.03]),
                             L["angle"], 0.0, 360.0, valinit=360.0, valfmt="%.0f°")

        self.msg = self.fig.text(0.06, 0.44, "", fontsize=9,
                                 va="top", wrap=True)

        self.tb_f.on_submit(self.on_text)
        self.tb_a.on_submit(self.on_text)
        self.tb_b.on_submit(self.on_text)
        self.radio.on_clicked(self.on_axis)
        self.slider.on_changed(self.on_slider)

        self.draw()

    # --- コールバック ---
    def on_text(self, _):
        self.text = self.tb_f.text
        try:
            self.a = float(sp.sympify(self.tb_a.text))
            self.b = float(sp.sympify(self.tb_b.text))
        except Exception:
            pass
        self.draw()

    def on_axis(self, label):
        self.axis = "x" if label == L["axis_x"] else "y"
        self.draw()

    def on_slider(self, val):
        self.theta = np.deg2rad(val)
        self.draw()

    # --- 描画 ---
    def draw(self):
        self.ax3d.clear()
        try:
            expr, f = parse_expr(self.text)
        except Exception as e:
            self.msg.set_text(L["err_expr"] % e)
            self.fig.canvas.draw_idle()
            return

        if self.b <= self.a:
            self.msg.set_text(L["err_range"])
            self.fig.canvas.draw_idle()
            return

        theta = max(self.theta, 1e-3)
        try:
            Xs, Ys, Zs = make_surface(f, self.a, self.b, self.axis, theta)
        except Diverges as e:
            self.msg.set_text(L["err_inf"] % e.x0)
            self.fig.canvas.draw_idle()
            return
        except Exception as e:
            self.msg.set_text(L["err_value"] % e)
            self.fig.canvas.draw_idle()
            return
        holes = list(f.filled)

        self.ax3d.plot_surface(Xs, Ys, Zs, rstride=3, cstride=3,
                               cmap="viridis", alpha=0.85,
                               linewidth=0, antialiased=True)

        # 母線（もとの曲線）
        u = np.linspace(self.a, self.b, N_U)
        fu = f(u)
        if self.axis == "x":
            self.ax3d.plot(u, fu, np.zeros_like(u), color="crimson", lw=2)
            axis_line = ([self.a, self.b], [0, 0], [0, 0])
        else:
            self.ax3d.plot(u, np.zeros_like(u), fu, color="crimson", lw=2)
            lo, hi = float(np.min(fu)), float(np.max(fu))
            axis_line = ([0, 0], [0, 0], [lo, hi])
        self.ax3d.plot(*axis_line, color="black", lw=1.2, ls="--")

        self.set_equal_aspect(Xs, Ys, Zs)
        self.ax3d.set_xlabel("X")
        self.ax3d.set_ylabel("Y")
        self.ax3d.set_zlabel("Z")

        try:
            v_num = volume(f, self.a, self.b, self.axis)
        except Diverges as e:
            self.msg.set_text(L["err_inf"] % e.x0)
            self.fig.canvas.draw_idle()
            return
        v_exact = exact_volume(expr, sp.Float(self.a), sp.Float(self.b), self.axis)
        lines = [L["vol_num"] % v_num]
        if v_exact is not None:
            lines.append(L["vol_exact"] % sp.nsimplify(v_exact, rational=False))
        if self.axis == "x":
            lines.append("V = π∫ f(x)² dx")
        else:
            lines.append("V = 2π∫ x·f(x) dx")
            if self.a < 0:
                lines.append(L["note_y"])
        for x0, val in holes:
            lines.append(L["note_hole"] % (x0, val))
        self.msg.set_text("\n".join(lines))
        self.fig.canvas.draw_idle()

    def set_equal_aspect(self, Xs, Ys, Zs):
        """3軸のスケールを揃える"""
        cx, cy, cz = [(np.max(A) + np.min(A)) / 2 for A in (Xs, Ys, Zs)]
        r = max(np.ptp(Xs), np.ptp(Ys), np.ptp(Zs)) / 2
        r = r if r > 0 else 1.0
        self.ax3d.set_xlim(cx - r, cx + r)
        self.ax3d.set_ylim(cy - r, cy + r)
        self.ax3d.set_zlim(cz - r, cz + r)


if __name__ == "__main__":
    app = App()
    plt.show()
