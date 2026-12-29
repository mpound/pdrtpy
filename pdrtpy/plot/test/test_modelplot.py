# test modelplot.ModelPlot
from astropy.nddata import StdDevUncertainty
from pdrtpy.measurement import Measurement
from pdrtpy.modelset import ModelSet
from pdrtpy.plot.modelplot import ModelPlot


class TestModelPlot:
    def test_multimeasurement_overlay(self):
        # this is a regression test for issue 94.
        # it should complete with no exception
        ms = ModelSet("wk2020", z=1)
        mp = ModelPlot(ms)
        m1 = Measurement(1.0, uncertainty=StdDevUncertainty(0.002), unit="erg s-1 cm-2", identifier="OI_145")
        m2 = Measurement(1 / 7.2e-2, uncertainty=StdDevUncertainty(1), unit="erg s-1 cm-2", identifier="OI_63")
        m3 = Measurement(1 / 3.0e-2, uncertainty=StdDevUncertainty(2), unit="erg s-1 cm-2", identifier="OI_63")
        mp.plot(
            "OI_145/OI_63",
            yaxis_unit="Habing",
            meas_color=["red", "orange"],
            measurements=[m1 / m2, m1 / m3],
            shading=False,
            cmap="viridis",
        )

    def test_overlay_added_model(self):
        # this is a regression test for issue 180.
        ms = ModelSet("wk2020", z=1)
        ratio = ms.get_model("CII_158") / ms.get_model("CO_1110")
        ms.add_model("CII_158/CO_1110", ratio, title=r"[C II] 158 $\mu$m / CO(J=11-10)")
        mp = ModelPlot(ms)
        m = Measurement(1e5, uncertainty=StdDevUncertainty(1e4), unit="", identifier="CII_158/CO_1110")
        mp.overlay([m])
        assert mp.axis[0].get_legend().get_title().get_text() == "Observed Ratios"
