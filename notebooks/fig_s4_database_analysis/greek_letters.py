"""Keep analysis names spelled out; generate Greek glyphs only for display."""

import re

GREEK_CODEPOINTS = {'alpha': 945, 'beta': 946, 'gamma': 947, 'delta': 948, 'epsilon': 949, 'zeta': 950, 'eta': 951, 'theta': 952, 'iota': 953, 'kappa': 954, 'lambda': 955, 'mu': 956, 'nu': 957, 'xi': 958, 'omicron': 959, 'pi': 960, 'rho': 961, 'sigma': 963, 'tau': 964, 'upsilon': 965, 'phi': 966, 'chi': 967, 'psi': 968, 'omega': 969}
GREEK_TO_NAMES = {ord(symbol): name for name, codepoint in GREEK_CODEPOINTS.items() for symbol in [chr(codepoint), chr(codepoint).upper()]}
GREEK_NAME_PATTERN = re.compile(r'(?<![A-Za-z])(' + '|'.join(GREEK_CODEPOINTS) + r')(?![A-Za-z])')

def spell_greek_letters(value):
    """Normalize externally supplied Greek glyphs to spelled-out names."""
    return str(value).translate(GREEK_TO_NAMES)

def greek_letters_for_display(value):
    """Render spelled-out Greek names in a display label without changing the data."""
    return GREEK_NAME_PATTERN.sub(lambda match: chr(GREEK_CODEPOINTS[match.group(0)]), str(value))
