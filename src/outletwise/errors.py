from __future__ import annotations

PREVIEW = 8


class OutletwiseError(Exception):
    pass


class OptionError(OutletwiseError, ValueError):
    pass


class DataError(OutletwiseError, ValueError):
    pass


class EnumerationError(OutletwiseError, ValueError):
    pass


class DistributionError(OutletwiseError, ValueError):
    pass


class ColorError(OutletwiseError, ValueError):
    pass


class UnknownOutletError(OutletwiseError, KeyError):
    pass


class UnknownTestError(OutletwiseError, KeyError):
    pass


class MissingDependencyError(OutletwiseError, ImportError):
    pass


def _choices(choices) -> str:
    quoted = [repr(c) for c in choices]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]


def _preview(values) -> str:
    values = list(values)
    shown = ", ".join(repr(v) for v in values[:PREVIEW])
    return shown + (", ..." if len(values) > PREVIEW else "")


def invalid_choice(name, value, choices) -> OptionError:
    return OptionError(f"{name} must be {_choices(choices)}, not {value!r}")


def missing_dependency(feature, install) -> MissingDependencyError:
    return MissingDependencyError(f"{feature} needs extra packages: pip install {install}")


def columns_not_found(columns, available) -> DataError:
    return DataError(f"columns {list(columns)} not found; the data has: {list(available)}")


def unknown_group(group_b, groups) -> DataError:
    return DataError(f"group_b={group_b!r} matches no cluster; the groups are: {_preview(groups)}")


def length_mismatch(lengths: dict) -> DataError:
    shown = ", ".join(f"{name} {size}" for name, size in lengths.items())
    return DataError(f"one entry per cluster is needed in every array, but the lengths differ ({shown})")


def unknown_outlet(outlet) -> UnknownOutletError:
    return UnknownOutletError(f"no cluster named {outlet!r}")


def unknown_tests(names, known) -> UnknownTestError:
    return UnknownTestError(f"unknown tests {_preview(names)}; choose from {_choices(sorted(known))}")


def observed_not_simulated(names) -> OptionError:
    return OptionError(f"observed p values given for tests that are not simulated: {_preview(names)}")


def too_many_assignments(expected, limit) -> EnumerationError:
    return EnumerationError(f"{expected:,} assignments exceed max_assignments ({limit:,})")


def no_logitnormal(mu, tau2) -> DistributionError:
    return DistributionError(f"no logit-normal with mean {mu} and variance {tau2}")


def no_mixture(mu, tau2) -> DistributionError:
    return DistributionError(f"no mixture with mean {mu} and variance {tau2}")


def untestable(n_a, n_b) -> DataError:
    return DataError(f"each group needs at least two clusters with units (group A has {n_a}, group B {n_b})")


def no_power_curve() -> OptionError:
    return OptionError("no power curve: the analysis ran with power=False or the scan stopped at its first step")


def unreadable_color(color) -> ColorError:
    return ColorError(f"cannot read the colour {color!r}: use hex ('#2a78d6'), RGB ((42, 120, 214)) "
                      f"or 'rgb(42, 120, 214)'")


def channel_too_high(scale, channels) -> ColorError:
    return ColorError(f"RGB channel above {scale}: {channels}")


def negative_channel(color) -> ColorError:
    return ColorError(f"negative channel in colour {color!r}")


def empty_colors() -> ColorError:
    return ColorError("colors is empty")
