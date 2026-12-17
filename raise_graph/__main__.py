"""Run the RAISE-Graph workflows from the project folder."""

import argparse
from pathlib import Path

import numpy as np

from . import alignment, evaluation, fib_sem, rankings, review


SAVED_WEIGHTS = Path('results/cryoet008_alignment_weights.csv')


def batch_review(cryo_dir, output, weights):
    image_dir = cryo_dir / 'image'
    rois = sorted({p.stem for p in image_dir.glob('CryoET*.tif*') if p.suffix.lower() in {'.tif', '.tiff'}})
    if len(rois) != 47:
        raise ValueError(f'Expected 47 CryoET volumes in {image_dir}, found {len(rois)}.')
    rows = []
    for roi in rois:
        print(f'\n{roi}')
        selected, candidates, blocks = review.run(
            roi, review.volume_image(image_dir, roi), cryo_dir / 'segmentations', weights, output / roi,
        )
        rows.append((roi, selected, candidates, blocks))
    review.write_csv(output / 'batch_index.csv', ['roi', 'selected_mask', 'candidate_count', 'review_blocks'], rows)
    print(f'Completed {len(rows)} tomograms and {sum(row[2] for row in rows)} candidates.')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Project folder with data/ and results/.')
    commands = parser.add_subparsers(dest='command', required=True)
    review_parser = commands.add_parser('review', help='Rank masks and create a review queue for one CryoET volume.')
    review_parser.add_argument('roi', help='Tomogram ID, such as CryoET001.')
    review_parser.add_argument('--method', choices=('disagreement', 'equal', 'learned'), default='equal')
    review_parser.add_argument('--weights', type=Path, default=SAVED_WEIGHTS, help='Learned z, y, x weights CSV.')
    review_parser.add_argument('--output', type=Path, help='Defaults to runs/<ROI>_<method>/.')
    batch = commands.add_parser('batch', help='Run learned review on all 47 CryoET volumes.')
    batch.add_argument('--weights', type=Path, default=SAVED_WEIGHTS)
    batch.add_argument('--output', type=Path, default=Path('runs/cryoet_batch'))
    train = commands.add_parser('train', help='Refit the alignment weights on CryoET008.')
    train.add_argument('--output', type=Path, default=Path('runs/cryoet008_alignment_weights.csv'))
    rank = commands.add_parser('rank', help='Regenerate a 3D or 2D challenge ranking CSV.')
    rank.add_argument('dimension', choices=('3d', '2d'))
    rank.add_argument('--output', type=Path, help='Defaults to runs/rankings_3d.csv or runs/rankings_2d_lamella.csv.')
    evaluate = commands.add_parser('evaluate', help='Regenerate triage and validate the submission against 3D references.')
    evaluate.add_argument('--batch-dir', type=Path, default=Path('runs/cryoet_batch'), help='Batch output folder.')
    evaluate.add_argument('--weights', type=Path, default=SAVED_WEIGHTS)
    evaluate.add_argument('--ranking', type=Path, default=Path('results/rankings_3d.csv'))
    evaluate.add_argument('--output', type=Path, default=Path('runs/evaluation'))
    evaluate.add_argument('--triage-only', action='store_true', help='Use only the batch outputs.')
    fib = commands.add_parser('evaluate-fib', help='Evaluate the FIB-SEM methods against the proofread slots.')
    fib.add_argument('--output', type=Path, default=Path('runs/fib_sem'))
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    root = args.root.resolve()
    cryo_dir = root / rankings.CRYOET_PATH
    try:
        if args.command == 'review':
            if args.method == 'disagreement':
                weights = np.zeros(3)
            else:
                weights = review.load_weights(root / args.weights)
                if args.method == 'equal':
                    weights = review.equal_weights(weights)
            output = root / (args.output or f'runs/{args.roi}_{args.method}')
            review.run(args.roi, review.volume_image(cryo_dir / 'image', args.roi),
                       cryo_dir / 'segmentations', weights, output)
            print(f'Outputs: {output}')
        elif args.command == 'batch':
            batch_review(cryo_dir, root / args.output, review.load_weights(root / args.weights))
        elif args.command == 'train':
            roi = 'CryoET008'
            alignment.train(roi, review.volume_image(cryo_dir / 'image', roi),
                            cryo_dir / 'segmentations', root / args.output)
        elif args.command == 'rank':
            if args.dimension == '3d':
                ranking = rankings.rank_3d(root)
                output = root / (args.output or 'runs/rankings_3d.csv')
            else:
                ranking = rankings.rank_2d(root / rankings.LAMELLA_PATH)
                output = root / (args.output or 'runs/rankings_2d_lamella.csv')
            output.parent.mkdir(parents=True, exist_ok=True)
            ranking.to_csv(output, index=False)
            print(f'Saved {len(ranking)} candidates to {output}')
        elif args.command == 'evaluate':
            learned = None if args.triage_only else review.load_weights(root / args.weights)
            evaluation.evaluate(root, root / args.batch_dir, root / args.output, root / args.ranking, learned)
        elif args.command == 'evaluate-fib':
            fib_sem.evaluate_fib_sem(root / rankings.LAMELLA_PATH, root / args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
