"""한글 그래프와 주행 영상에 사용할 글꼴을 설정합니다."""
from pathlib import Path
import warnings

_FONT_NAME = None


def setup_korean_font():
    """동봉 글꼴을 우선 등록하고 Matplotlib의 한글 표시를 설정합니다.

    시스템에 글꼴을 설치하지 않습니다. 반환값은 선택한 글꼴 이름입니다.
    """
    global _FONT_NAME
    import matplotlib
    from matplotlib import font_manager

    if _FONT_NAME is None:
        bundled = (Path(__file__).resolve().parents[1] / "assets" / "fonts"
                   / "NotoSansCJKkr-Regular.otf")
        if bundled.is_file():
            font_manager.fontManager.addfont(str(bundled))
            _FONT_NAME = font_manager.FontProperties(fname=str(bundled)).get_name()
        else:
            # system fonts installed after matplotlib built its cache are not in ttflist: register them directly
            for f in ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                      "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
                if Path(f).is_file():
                    font_manager.fontManager.addfont(f)
            available = {font.name for font in font_manager.fontManager.ttflist}
            candidates = ("Noto Sans CJK KR", "Noto Sans KR", "NanumGothic",
                          "Malgun Gothic", "AppleGothic")
            _FONT_NAME = next((name for name in candidates if name in available),
                              "DejaVu Sans")
            if _FONT_NAME == "DejaVu Sans":
                warnings.warn("한글 글꼴을 찾지 못했습니다. assets/fonts 폴더를 확인하세요.",
                              RuntimeWarning, stacklevel=2)
    matplotlib.rcParams["font.family"] = [_FONT_NAME, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return _FONT_NAME
