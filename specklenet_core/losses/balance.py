#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    Relative weighting of two loss terms by the running ratio of their magnitudes, so that a weight of
    one means "as important as the reconstruction" whatever the units of the second term.
"""


class LossBalancer:
    """Exponential moving averages of two terms and the factor that brings the second to the scale of the first."""

    def __init__(self, momentum=0.99):
        self.momentum = float(momentum)
        self.ema_main = None
        self.ema_other = None

    def update(self, main, other):
        main, other = float(main), float(other)
        if self.ema_main is None:
            self.ema_main, self.ema_other = main, other
        else:
            m = self.momentum
            self.ema_main = m * self.ema_main + (1 - m) * main
            self.ema_other = m * self.ema_other + (1 - m) * other
        return self.factor

    @property
    def factor(self):
        if self.ema_main is None or self.ema_other is None or self.ema_other <= 0:
            return 1.0
        return self.ema_main / self.ema_other

    def state_dict(self):
        return {"ema_main": self.ema_main, "ema_other": self.ema_other, "momentum": self.momentum}

    def load_state_dict(self, d):
        self.ema_main, self.ema_other, self.momentum = d["ema_main"], d["ema_other"], d["momentum"]
