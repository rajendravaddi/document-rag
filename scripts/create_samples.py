"""Generate original, non-sensitive PDFs for repeatable learning exercises."""
from pathlib import Path
import pymupdf

PAGES = {
    'atlas.pdf': [
        'Atlas project brief\nAtlas launched in March 2026. Mira owns the project.\nThe approved budget is 500 credits.',
        'Atlas delivery plan\nThe pilot runs for six weeks. The launch location is Pune.\nSuccess means processing 100 documents per day.'
    ],
    'support.pdf': [
        'Support policy\nStandard support responds within two business days.\nThe support contact is the Operations team.',
        'Atlas support agreement\nAtlas uses standard support. Its maintenance window is Sunday 02:00 to 03:00 UTC.'
    ]
}


def main():
    Path('data').mkdir(exist_ok=True)
    for name, pages in PAGES.items():
        path = Path('data') / name
        if path.exists():
            print(f'Skipped existing {path}')
            continue
        with pymupdf.open() as doc:
            for text in pages:
                doc.new_page().insert_text((72, 72), text, fontsize=12)
            doc.save(path)
        print(f'Created {path}')


if __name__ == '__main__':
    main()
