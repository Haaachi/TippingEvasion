"""Export standalone panels without changing the accepted composites."""
from pathlib import Path
import json
import shutil

FORMATS = ('png', 'pdf', 'svg')


def copy_panel(source, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in FORMATS:
        shutil.copyfile(Path(source).with_suffix('.' + ext), folder / f'{name}.{ext}')


def export_axes(fig, output, name, colorbar=None):
    """Keep one plotting axes at a time, with its insets, legends and colorbar.

    Used only after the composite has been saved. No plotted data are changed.
    A shared figure legend is repeated beneath each relevant standalone panel.
    """
    axes = [ax for ax in fig.axes if ax is not colorbar]
    folder = Path(output) / name / 'panels'
    folder.mkdir(parents=True, exist_ok=True)
    labels = list('abcdefghijklmnopqrstuvwxyz'[:len(axes)])
    removed = []
    for text in list(fig.texts) + [t for ax in axes for t in ax.texts]:
        if text.get_text().strip() in labels and text.get_fontweight() in ('bold', 700):
            removed.append(text.get_text())
            text.set_visible(False)
    shared = list(fig.legends)
    for legend in shared:
        legend.set_visible(False)
    cb_position = colorbar.get_position().frozen() if colorbar is not None else None
    for letter, active in zip(labels, axes):
        for ax in axes:
            ax.set_visible(ax is active)
        temporary_legends = []
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        plot_box = active.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        if colorbar is not None:
            pos = active.get_position()
            colorbar.set_position([plot_box.x1 + .025, pos.y0, cb_position.width, pos.height])
        for legend in shared:
            temporary_legends.append(fig.legend(
                handles=legend.legend_handles,
                labels=[t.get_text() for t in legend.get_texts()],
                title=legend.get_title().get_text(), ncol=2,
                fontsize=legend.get_texts()[0].get_fontsize(),
                title_fontsize=legend.get_title().get_fontsize(),
                frameon=False, loc='upper center',
                bbox_to_anchor=((plot_box.x0 + plot_box.x1)/2, plot_box.y0 - .025)))
        # Tight output includes tick labels, titles, annotations and shared keys.
        for ext in FORMATS:
            fig.savefig(folder / f'{name}_{letter}.{ext}', dpi=300,
                        bbox_inches='tight', pad_inches=.06)
        for legend in temporary_legends:
            legend.remove()
    for ax in axes:
        ax.set_visible(True)
    if colorbar is not None:
        colorbar.set_position(cb_position)
    (folder / 'PANELS.json').write_text(json.dumps({
        'figure': name, 'panels': labels, 'panel_letters_removed': removed,
        'source': 'native Matplotlib artists; data unchanged',
        'shared_legend_repeated': bool(shared),
        'shared_colorbar_repeated': colorbar is not None,
    }, indent=2) + '\n')


def export_author_panels(composite, folder):
    """Pixel-preserving crops from accepted Figure 1, below the letter bands."""
    from PIL import Image
    import pymupdf as fitz
    image = Image.open(composite).convert('RGB')
    assert image.size == (1937, 1406)
    boxes = {'a': (40, 45, 1937, 545),
             'b': (40, 610, 975, 1380),
             'c': (1030, 620, 1937, 1380)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for letter, box in boxes.items():
        stem = folder / f'Figure_1_{letter}'
        image.crop(box).save(stem.with_suffix('.png'), dpi=(300, 300))
        doc = fitz.open()
        page = doc.new_page(width=(box[2]-box[0])*72/300, height=(box[3]-box[1])*72/300)
        page.insert_image(page.rect, filename=str(stem.with_suffix('.png')))
        doc.save(stem.with_suffix('.pdf'))
        stem.with_suffix('.svg').write_text(page.get_svg_image())
        doc.close()
    (folder / 'PANELS.json').write_text(json.dumps({
        'figure': 'Figure_1', 'panels': list(boxes), 'crop_boxes_pixels': boxes,
        'source': 'accepted composite PNG',
        'representation': 'Raster crops; PDF/SVG embed the original-resolution pixels.',
        'panel_letters': 'Excluded by cropping only blank/letter margins.',
    }, indent=2) + '\n')
