"""BT2 — Test độc lập. Đọc mẫu Train đã lưu; vẽ A, B, D bằng cùng một file Test.

Chạy sau xulytrain.py: python chaytest.py
Chọn file minh họa cụ thể: python chaytest.py --example 32MTP/a.wav
Hình A-D: results_bt2/figures/<cấu hình được chọn>/presentation/
"""
from xulytrain import *


# ==================== CODE VẼ D: SO KHỚP VÀ ĐÁNH GIÁ ====================
def plot_matching(M, C, lab, item, k, folder):
    """Một file Test -> vector trung bình 13D -> 5K khoảng cách -> nhãn."""
    path, speaker, truth = item
    prediction, distances, winner = predict(C, lab, M)
    names = [f'/{v}/-{i % k + 1}' for i, v in enumerate(lab)]
    colors = [COLORS[VOWELS.index(v)] for v in lab]

    # VẼ D01: khoảng cách Euclidean thật trong 13D, khoanh mẫu gần nhất.
    fig, ax = plt.subplots(figsize=(max(12, len(distances) * .36), 5))
    bars = ax.bar(range(len(distances)), distances, color=colors, alpha=.8)
    bars[winner].set_edgecolor('black')
    bars[winner].set_linewidth(3)
    ax.annotate(f'MIN = {distances[winner]:.2f}',
                xy=(winner, distances[winner]), xytext=(0, 18),
                textcoords='offset points', ha='center',
                arrowprops=dict(arrowstyle='->'))
    ax.set(xticks=range(len(names)), xticklabels=names, xlabel='Train template',
           ylabel='Euclidean distance (13D)', ylim=(0, max(distances) * 1.2),
           title=f'D01. {speaker}/{path.name}: truth=/{truth}/ -> prediction=/{prediction}/ | K={k}')
    ax.tick_params(axis='x', rotation=60 if k > 5 else 45, labelsize=9)
    savefig(fig, folder / f'D01_distances_K{k}.png',
            'Decision: label of the closest template using ALL 13 MFCC coefficients.')

    # VẼ D02: vị trí file Test và các mẫu trên c1,c2, đường nối đến mẫu thắng.
    # Mẫu thắng vẫn được chọn bằng 13D, không tính lại quyết định trong 2D.
    mean = M.mean(axis=0)
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, v in enumerate(VOWELS):
        points = C[lab == v]
        ax.scatter(points[:, 1], points[:, 2], marker='X', s=130,
                   color=COLORS[i], edgecolor='black', label=f'/{v}/ templates')
    ax.scatter(mean[1], mean[2], marker='*', s=260, color='gold', edgecolor='black', label='Test file mean')
    ax.plot([mean[1], C[winner, 1]], [mean[2], C[winner, 2]], 'k--', label='Winner selected in 13D')
    ax.set(xlabel='MFCC c1', ylabel='MFCC c2', title=f'D02. Same Test file | truth=/{truth}/, prediction=/{prediction}/')
    ax.legend()
    savefig(fig, folder / f'D02_matching_2d_K{k}.png',
            '2D display only: the closest point on this plot may differ from the nearest template in 13D.')


def plot_evaluation(selected_runs, comparison, selected, best, tied_best, folder):
    """Các hình đánh giá dùng toàn bộ Test; không dùng một file để tính accuracy."""
    total = int(selected_runs[best][0].sum())
    best_accuracy = selected_runs[best][1]

    # VẼ D03: Mean là đối chứng; khảo sát K-means K=2..5 theo đề BT2.
    fig, ax = plt.subplots(figsize=(max(10, len(KS) * 1.4), 5))
    accuracies = [selected_runs[k][1] for k in KS]
    bars = ax.bar(range(len(KS)), accuracies,
                  color=['green' if k in tied_best else 'steelblue' for k in KS])
    for bar, k in zip(bars, KS):
        correct = int(np.trace(selected_runs[k][0]))
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{correct}/{total}\n{selected_runs[k][1]:.2f}%', ha='center', fontsize=10)
    ax.set(xticks=range(len(KS)), xticklabels=['Mean (1)' if k == 1 else str(k) for k in KS],
           ylim=(0, 112), xlabel='K per vowel', ylabel='Test accuracy (%)',
           title=f'D03. MFCC13 | {selected} | best K={", ".join(map(str, tied_best))}')
    savefig(fig, folder / 'D03_accuracy_by_K.png',
            f'Best among K={KS[1]}..{KS[-1]}: {best_accuracy:.2f}%. Smallest tied K={best} used for detailed figures.')

    for k in (1, best):
        matrix, accuracy, _, _ = selected_runs[k]
        recall = np.diag(matrix) / matrix.sum(axis=1)
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0)

        # VẼ D04: hàng = nhãn đúng; cột = dự đoán; mỗi ô là số file Test.
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(matrix, cmap='Blues', vmin=0)
        fig.colorbar(im, ax=ax, label='File count')
        for i in range(5):
            for j in range(5):
                ax.text(j, i, matrix[i, j], ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.max() / 2 else 'black')
        for i in np.flatnonzero(recall == recall.max()):
            ax.add_patch(Rectangle((i-.48, i-.48), .96, .96, fill=False, ec='green', lw=3))
        for i in np.flatnonzero(recall == recall.min()):
            ax.add_patch(Rectangle((i-.38, i-.38), .76, .76, fill=False, ec='orange', lw=3))
        if off_diagonal.max() > 0:
            for i, j in np.argwhere(off_diagonal == off_diagonal.max()):
                ax.add_patch(Rectangle((j-.48, i-.48), .96, .96, fill=False, ec='red', lw=3, ls='--'))
        ax.set(xticks=range(5), yticks=range(5), xticklabels=VOWELS, yticklabels=VOWELS,
               xlabel='Predicted label', ylabel='True label', title=f'D04. K={k} | {accuracy:.2f}% | {total} Test files')
        savefig(fig, folder / f'D04_confusion_K{k}.png',
                'Green: highest recall. Orange: lowest recall. Red dashed: most frequent confusion. All ties highlighted.')

    lookup = {(r['config'], r['K']): r for r in comparison}

    # VẼ D05: Train-fit và Test cạnh nhau, không gọi Train-fit là validation.
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(KS))
    ax.bar(positions-.18, [lookup[selected, k]['train_accuracy'] for k in KS], width=.35, label='Train fit')
    ax.bar(positions+.18, [lookup[selected, k]['test_accuracy'] for k in KS], width=.35, label='Test')
    ax.set(xticks=positions, xticklabels=KS, ylim=(0, 105), xlabel='K (1 = Mean)',
           ylabel='Accuracy (%)', title=f'D05. Train/Test | {selected}')
    ax.legend()
    savefig(fig, folder / 'D05_train_test_by_K.png', 'Pipeline configuration selected by Train fit; Test scores reported separately.')

    # VẼ D06: các cấu hình còn lại chỉ là khảo sát, không chọn lại pipeline theo Test.
    names = list(dict.fromkeys(r['config'] for r in comparison))
    fig, ax = plt.subplots(figsize=(12, max(6, len(names) * .4)))
    positions = np.arange(len(names))
    ax.barh(positions-.18, [lookup[name, 1]['test_accuracy'] for name in names], height=.35, label='Mean')
    ax.barh(positions+.18, [lookup[name, best]['test_accuracy'] for name in names], height=.35, label=f'K={best}')
    ax.set(yticks=positions, yticklabels=names, xlim=(0, 100), xlabel='Test accuracy (%)',
           title='D06. One-factor experiments (exploratory Test scores)')
    ax.invert_yaxis()
    ax.legend()
    savefig(fig, folder / 'D06_exploratory_configs.png', 'These Test comparisons are not used to choose the pipeline configuration.')


# ==================== IN BẢNG KẾT QUẢ TRÊN TERMINAL ====================
def print_result_tables(rows, selected, tied_best):
    """Chỉ định dạng kết quả đã tính; không tạo thêm file trong results_bt2."""
    names = list(dict.fromkeys(row['config'] for row in rows))
    lookup = {(row['config'], int(row['K'])): row for row in rows}
    print('\nKET QUA KHAO SAT TEST - MFCC13', flush=True)

    # Mỗi bảng tối đa 5 cột K để không bị tràn terminal.
    for start in range(0, len(KS), 5):
        columns = KS[start:start+5]
        labels = ['Mean' if k == 1 else f'K={k}' for k in columns]
        header = f'{"Cau hinh":<26} | ' + ' | '.join(f'{label:>8}' for label in labels)
        line = '-' * len(header)
        print(line)
        print(header)
        print(line)
        for name in names:
            label = ('* ' if name == selected else '  ') + name
            values = ' | '.join(f'{float(lookup[name, k]["test_accuracy"]):7.2f}%' for k in columns)
            print(f'{label:<26} | {values}')
        print(line)
    print('* Cau hinh da chon theo Train; khong chon lai cau hinh theo bang Test.')

    print(f'\nKET QUA CHI TIET: {selected} | N_MFCC=13')
    print('-' * 67)
    print(f'{"K":<10} | {"Dung":>5} | {"Sai":>5} | {"Tong":>5} | {"Chinh xac":>10} | Ghi chu')
    print('-' * 67)
    for k in KS:
        row = lookup[selected, k]
        correct = int(row['correct'])
        total = int(row['total'])
        label = 'Mean (1)' if k == 1 else str(k)
        note = 'Cao nhat' if k in tied_best else ('Doi chung' if k == 1 else '')
        accuracy = float(row['test_accuracy'])
        print(f'{label:<10} | {correct:>5} | {total-correct:>5} | {total:>5} | {accuracy:9.2f}% | {note}')
    print('-' * 67, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', type=Path, default=DATA / 'NguyenAmKiemThu-16k')
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--example', type=Path, help='File relative to Test folder, e.g. 32MTP/a.wav')
    args = ap.parse_args()
    out = args.out
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('k_values') != list(KS):
        raise ValueError('Dai K cua model khong khop. Chay lai python xulytrain.py truoc khi Test.')
    items = list_files(args.test)
    if set(s for _, s, _ in items) & set(manifest['train_speakers']):
        raise ValueError('Trùng speaker Train/Test')
    test_hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p, _, _ in items}
    if test_hashes & set(manifest['train_sha256']):
        raise ValueError('Trùng WAV Train/Test')
    example_index = 0
    if args.example is not None:
        requested = (args.test / args.example).resolve()
        matches = [i for i, (path, _, _) in enumerate(items) if path.resolve() == requested]
        if not matches:
            ap.error('--example must identify a WAV in the Test dataset')
        example_index = matches[0]

    X = [load_wav(path) for path, _, _ in items]
    rows = []
    selected = manifest['selected']
    selected_runs = {}
    selected_predictions = {}
    with np.load(out / 'models.npz', allow_pickle=False) as model:
        for record in manifest['configs']:
            name = record['name']
            c = Config(**record['config'])

            # XỬ LÝ A, B: cùng thuật toán Train; trung bình frame cho mỗi file Test.
            F = [extract(x, c)[0] for x in X]
            for k in KS:
                C = model[f'{name}__C{k}']
                lab = model[f'{name}__L{k}']
                predictions = []
                matrix = np.zeros((5, 5), int)
                for (path, speaker, truth), features in zip(items, F):

                    # XỬ LÝ D: tự tính đủ 5/5K khoảng cách 13D, chọn nhỏ nhất.
                    prediction, _, _ = predict(C, lab, features)
                    matrix[VOWELS.index(truth), VOWELS.index(prediction)] += 1
                    if name == selected:
                        predictions.append(dict(file=str(path.relative_to(args.test)),
                                                label=truth, prediction=prediction,
                                                correct=int(prediction == truth)))
                accuracy = 100 * np.trace(matrix) / matrix.sum()
                rows.append(dict(config=name, K=k, test_accuracy=accuracy,
                                 correct=int(np.trace(matrix)), total=int(matrix.sum())))
                if name == selected:
                    selected_runs[k] = (matrix, accuracy, C, lab)
                    selected_predictions[k] = predictions
            print(f'Da test: {name}', flush=True)

    # Theo đề BT2: confusion matrix cao nhất trong K=2..5 trên Test.
    # Nếu hòa, báo cáo mọi K đồng hạng; dùng K nhỏ nhất cho hình chi tiết.
    best_accuracy = max(selected_runs[k][1] for k in KS[1:])
    tied_best = [k for k in KS[1:] if selected_runs[k][1] == best_accuracy]
    best = min(tied_best)
    matrix, accuracy, C, lab = selected_runs[best]

    # Chỉ xuất bảng dự đoán và confusion matrix của K được chọn báo cáo.
    # Không xuất 140 file chi tiết cho mọi cấu hình và mọi K như trước.
    write_csv(out / 'predictions.csv', selected_predictions[best])
    write_csv(out / 'confusion_matrix.csv',
              [dict(true_label=v, **{u: int(matrix[i, j]) for j, u in enumerate(VOWELS)})
               for i, v in enumerate(VOWELS)])
    selected_config = next(r['config'] for r in manifest['configs'] if r['name'] == selected)
    c = Config(**selected_config)
    figure_folder = out / 'figures' / selected / 'presentation'
    figure_folder.mkdir(parents=True, exist_ok=True)

    # CODE VẼ A, B: chọn một file Test cố định; dùng lại đúng file này ở D.
    features, details = extract(X[example_index], c, detail=True)
    example_item = items[example_index]
    example_name = str(example_item[0].relative_to(args.test))
    plot_steps(X[example_index], features, details, c, figure_folder, example_name)

    # CODE VẼ D01-D02: các mẫu Train đã lưu; chỉ nhận dạng, không fit trên Test.
    plot_matching(features, C, lab, example_item, best, figure_folder)

    with (out / 'train_accuracy.csv').open(encoding='utf-8-sig', newline='') as handle:
        train_rows = list(csv.DictReader(handle))
    train_map = {(r['config'], int(r['K'])): float(r['train_accuracy']) for r in train_rows}
    config_map = {r['name']: r['config'] for r in manifest['configs']}
    comparison = [dict(**r, train_accuracy=train_map[r['config'], r['K']], **config_map[r['config']]) for r in rows]
    write_csv(out / 'comparison_train_test.csv', comparison)

    # CODE VẼ D03-D06: accuracy, confusion matrix và đối chiếu toàn bộ Test.
    plot_evaluation(selected_runs, comparison, selected, best, tied_best, figure_folder)

    write_csv(out / 'accuracy_by_K.csv',
              [dict(K=k, N_MFCC=13, correct=int(np.trace(selected_runs[k][0])),
                    total=int(selected_runs[k][0].sum()), test_accuracy=selected_runs[k][1]) for k in KS])
    summary = (f'Train-selected config: {selected}\n'
               f'Best reported Test K ({KS[1]}..{KS[-1]}): {tied_best}, {accuracy:.4f}%\n'
               f'Smallest tied K used for detailed figures: {best}\n'
               f'Train: {manifest["train_files"]} files, {len(manifest["train_speakers"])} speakers\n'
               f'Test: {len(items)} files, {len(set(s for _, s, _ in items))} speakers\n'
               f'Same Test example for A/B/D: {example_name}\n'
               'Test all other configurations: exploratory only; not used to select config.\n'
               f'predictions.csv and confusion_matrix.csv: K={best}, config={selected}\n'
               'models.npz + manifest.json: saved Train templates and feature settings.\n'
               'train_accuracy.csv + comparison_train_test.csv: compact experiment tables.\n'
               'accuracy_by_K.csv: required comparison at fixed MFCC13.\n')
    (out / 'summary.txt').write_text(summary, encoding='utf-8')
    print_result_tables(rows, selected, tied_best)
    print(f'K={best} duoc dung cho predictions.csv va confusion_matrix.csv.', flush=True)
    print('A-D figures:', figure_folder, flush=True)


if __name__ == '__main__':
    main()
