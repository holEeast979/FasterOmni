"""Check figure labels and bounds."""
def validate_layout(fig):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    texts=[t for t in fig.texts if t.get_visible() and t.get_text()]
    for ax in fig.axes:
        candidates=[*ax.texts,ax._left_title]
        if ax.axison:candidates.extend([*ax.get_xticklabels(),*ax.get_yticklabels(),ax.xaxis.label,ax.yaxis.label])
        texts.extend(t for t in candidates if t.get_visible() and t.get_text())
        if ax.get_legend():texts.extend(ax.get_legend().get_texts())
    for text in texts:
        bbox=text.get_window_extent(renderer)
        if bbox.x0<bounds.x0-1 or bbox.y0<bounds.y0-1 or bbox.x1>bounds.x1+1 or bbox.y1>bounds.y1+1:
            raise ValueError(f"Clipped text: {text.get_text()!r}")
    for i,left in enumerate(texts):
        for right in texts[i+1:]:
            if left.get_window_extent(renderer).overlaps(right.get_window_extent(renderer)):
                raise ValueError(f"Overlapping text: {left.get_text()!r}, {right.get_text()!r}")
