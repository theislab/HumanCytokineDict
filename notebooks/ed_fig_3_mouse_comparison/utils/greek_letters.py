"""Normalize external Greek labels without embedding Greek characters in code."""
import unicodedata

GREEK_NAMES = ('alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'omicron', 'pi', 'rho', 'sigma', 'tau', 'upsilon', 'phi', 'chi', 'psi', 'omega')

def spell_greek(value):
    text = str(value)
    for name in GREEK_NAMES:
        unicode_name = 'LAMDA' if name == 'lambda' else name.upper()
        text = text.replace(unicodedata.lookup(f'GREEK SMALL LETTER {unicode_name}'), name)
        text = text.replace(unicodedata.lookup(f'GREEK CAPITAL LETTER {unicode_name}'), name)
    return text

def display_greek(value):
    text = str(value)
    for name in sorted(GREEK_NAMES, key=len, reverse=True):
        unicode_name = 'LAMDA' if name == 'lambda' else name.upper()
        text = text.replace(name, unicodedata.lookup(f'GREEK SMALL LETTER {unicode_name}'))
    return text
