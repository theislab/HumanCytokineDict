"""Compact display labels for the mouse comparison panels."""
CELL_LABELS = {
    'B_cell': 'B',
    'B cell': 'B',
    'T_cell_CD4': 'CD4 T',
    'CD4 T cell': 'CD4 T',
    'T_cell_CD8': 'CD8 T',
    'CD8 T cell': 'CD8 T',
    'T_cell_Ki67': 'Cycling T',
    'T_cell_gd': 'T gamma delta',
    'NK_cell': 'NK',
    'Monocyte': 'Mono',
    'Macrophage': 'Macro',
    'Neutrophil': 'Neut',
    'Basophil': 'Baso',
    'Mast_cell': 'Mast'
    }

def short_cell_label(value):
    return CELL_LABELS.get(str(value), str(value).replace('_', ' '))

def short_pair_label(value):
    mouse, human = str(value).split('__', 1)
    return f'{human} / {short_cell_label(mouse)}' if mouse in ['cDC1', 'cDC2', 'Macrophage'] else short_cell_label(human)
