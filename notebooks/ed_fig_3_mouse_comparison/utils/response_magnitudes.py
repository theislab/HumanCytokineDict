"""Strong-impact annotations for the mouse comparison."""


def annotate_strong_responses(frame, matched):
    columns = ['celltype_pair', 'cytokine', 'strong_human', 'strong_mouse', 'strong_both']
    frame = frame.drop(columns=['strong_human', 'strong_mouse', 'strong_both'], errors='ignore')
    return frame.merge(matched[columns], on=['celltype_pair', 'cytokine'], how='left', validate='many_to_one')
