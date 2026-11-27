"""Single-page local image demo. Run: python -m streamlit run streamlit_app.py"""
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
import os
for variable in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = os.environ.get('VN_ALPR_THREADS', '1')

import cv2
import joblib
import streamlit as st
from src.recognition import normalize_character, features

from src.pipeline import annotate, config_for, decode_image, recognize, serializable_prediction
from src.pipeline import read_image, prepare_mask, recognize_plate
from src.training_data import prepare_review, read_review, review_statistics, save_review
from src.pretrained import PretrainedReader, model_paths
from src.experiments import run_study, benchmark_otsu, METHOD_LABELS
import app as training_commands

# A running Streamlit session can retain the CLI module from before a new
# training entry point was added. Refresh that stale module before binding it.
if not callable(getattr(training_commands, 'train_automatic', None)):
    training_commands = importlib.reload(training_commands)
train = training_commands.train
train_automatic = training_commands.train_automatic

ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner=False)
def load_pretrained(directory, signature):
    return PretrainedReader(directory)


def get_pretrained(workspace=ROOT):
    directory = Path(workspace) / 'models/pretrained'
    paths = model_paths(directory)
    signature = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)
    return load_pretrained(str(directory), signature)


@st.cache_resource(show_spinner=False)
def load_model(path, modified_ns, size):
    # This is a local developer-provided model, never a user-uploaded pickle.
    classifier = joblib.load(path)
    if not callable(getattr(classifier, 'predict', None)):
        raise ValueError('Model không có hàm predict phù hợp.')
    return classifier


def show_step(label, frame):
    # Bound preview payloads; stretch within the column rather than letting
    # intrinsic image widths expand the page. Inference arrays stay unchanged.
    height, width = frame.shape[:2]
    display_width = min(480, max(1, round(width * 320 / height)))
    scale = min(1.0, display_width / width, 320 / height)
    preview = frame
    if scale < 1:
        preview = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                             interpolation=cv2.INTER_AREA)
    st.image(preview, caption=label, channels='BGR' if frame.ndim == 3 else 'RGB',
             width='stretch', output_format='PNG')


@st.cache_data(show_spinner=False)
def model_fingerprint(path, modified_ns, size):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_report(path):
    try:
        if not path.is_file():
            return None
        if path.stat().st_size > 20 * 1024 * 1024:
            st.warning('File báo cáo quá lớn để hiển thị (giới hạn 20 MB).')
            return None
        report = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(report, dict):
            raise ValueError('Report must be an object')
        return report
    except (OSError, UnicodeError, ValueError):
        st.warning('Không đọc được file báo cáo JSON. Kiểm tra đường dẫn và định dạng.')
        return None


def show_classification_scores(label, score):
    if not isinstance(score, dict):
        return
    valid = lambda value: isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1
    accuracy, macro_f1 = score.get('accuracy'), score.get('macro_f1')
    if not valid(accuracy) or not valid(macro_f1):
        st.warning('Báo cáo chưa có Accuracy/F1 hợp lệ.')
        return
    columns = st.columns(3)
    columns[0].metric(f'Accuracy · {label}', f'{accuracy:.2%}')
    columns[1].metric(f'Macro F1 · {label}', f'{macro_f1:.4f}')
    samples = score.get('samples')
    columns[2].metric(f'Số mẫu · {label}', str(samples) if isinstance(samples, int) and samples >= 0 else 'Chưa có')
    classes = score.get('class_order', [])
    matrix = score.get('confusion_matrix_rows_true_columns_predicted', [])
    if (isinstance(classes, list) and 0 < len(classes) <= 100 and all(isinstance(item, str) for item in classes)
            and isinstance(matrix, list) and len(matrix) == len(classes)
            and all(isinstance(row, list) and len(row) == len(classes) for row in matrix)):
        st.caption('Ma trận nhầm lẫn: hàng là nhãn thật, cột là dự đoán.')
        st.dataframe([{'Nhãn thật': name, **{f'Đoán {predicted}': value for predicted, value in zip(classes, row)}}
                      for name, row in zip(classes, matrix)], hide_index=True)


def show_training_results(path, signature):
    with st.expander('Kết quả huấn luyện Baseline HOG + SVM'):
        if signature is None or not path.is_file():
            st.info('Chưa có model OCR đã huấn luyện. Bấm Train tự động để tạo model và báo cáo kết quả.')
            return
        digest = model_fingerprint(*signature)
        metadata = read_report(Path(str(path) + '.metadata.json'))
        if metadata is None:
            st.info('Chưa có báo cáo train đi kèm model. Lệnh train sẽ tạo file .metadata.json cùng model.')
        elif metadata.get('model_sha256') != digest:
            st.warning('Báo cáo train chưa xác minh được với model đang chọn. Không hiển thị số liệu để tránh ghép nhầm model.')
        else:
            kind = metadata.get('data_kind', 'unspecified')
            automatic = metadata.get('label_quality') == 'automatic_unverified'
            if automatic:
                st.warning('Model được train từ nhãn ký tự tự động, chưa duyệt bằng mắt. Accuracy train chỉ đo độ khớp với nhãn tự sinh; xem CER và Full Plate Accuracy trên validation bên dưới.')
            if kind == 'synthetic':
                st.warning('Model này dùng dữ liệu giả lập để kiểm thử phần mềm; số liệu không phản ánh chất lượng trên biển số thật.')
            elif kind != 'real':
                st.caption('Nguồn dữ liệu chưa được khai báo là dữ liệu thật; kiểm tra báo cáo trước khi sử dụng trong đồ án.')
            st.write(f"Model: HOG + {str(metadata.get('method', 'chưa rõ')).upper()}")
            st.caption(f"Thời điểm train (UTC): {metadata.get('created_at_utc', 'Chưa ghi nhận')}")
            columns = st.columns(3)
            columns[0].metric('Mẫu train gồm biến thể', str(metadata.get('samples_including_variants', 'Chưa có')))
            classes = metadata.get('classes', [])
            columns[1].metric('Số lớp ký tự', str(len(classes)) if isinstance(classes, list) else 'Chưa có')
            duration = metadata.get('fit_seconds')
            columns[2].metric('Thời gian fit HOG + model', f'{duration:.2f} s' if isinstance(duration, (int, float)) and duration >= 0 else 'Chưa có')
            if isinstance(metadata.get('unique_glyphs'), int):
                st.caption(f"Số glyph gốc: {metadata['unique_glyphs']}. Các biến thể tiền xử lý của cùng glyph không phải mẫu độc lập.")
            counts = metadata.get('class_counts', {})
            if isinstance(counts, dict) and counts and all(isinstance(count, int) and count >= 0 for count in counts.values()):
                st.caption('Phân bố mẫu train theo ký tự, bao gồm biến thể tiền xử lý.')
                st.bar_chart([{'Ký tự': label, 'Số mẫu': count} for label, count in counts.items()], x='Ký tự', y='Số mẫu')
            scores = metadata.get('scores', {})
            if isinstance(scores, dict) and scores:
                split = st.selectbox('Tập kết quả', list(scores), key='training_score_split')
                if split == 'train':
                    st.caption('Độ khớp nhãn tự động trên tập fit; chưa phải độ chính xác glyph có nhãn chuẩn.' if automatic else 'Accuracy trên tập đã dùng để fit; chưa phải kết quả tổng quát hóa hoặc độ chính xác cả biển.')
                else:
                    st.caption('Đánh giá bộ phân loại trên crop ký tự có nhãn; chưa phải kết quả end-to-end.')
                show_classification_scores(split, scores[split])
            if (not isinstance(scores, dict) or 'validation' not in scores) and not metadata.get('validation_plate_scores'):
                st.info('Chưa có kết quả validation được lưu.')
            if not isinstance(scores, dict) or 'test' not in scores:
                st.info('Chưa có kết quả test được lưu.')
            messages = metadata.get('fit_warnings', [])
            for message in messages if isinstance(messages, list) else []:
                st.warning(str(message))
            for split, classes in metadata.get('held_out_unseen_classes', {}).items():
                if classes:
                    st.warning(f"{split} có lớp chưa được học ở train: {', '.join(classes)}. Các mẫu này vẫn được tính lỗi.")
            if metadata.get('preprocessing') == 'whole_plate_four_variants':
                st.caption('Điểm ký tự gộp bốn biến thể mask trên box tự sinh, chưa phải accuracy glyph chuẩn.' if automatic else 'Điểm ký tự gộp bốn biến thể Otsu/CLAHE/Adaptive trên box đã duyệt; chưa đo lỗi phân đoạn tự động hoặc đọc đúng cả biển.')
            plate_scores = metadata.get('validation_plate_scores', [])
            if plate_scores:
                st.subheader('Validation riêng của Baseline SVM · các biến thể mask')
                st.caption('Đáp án là chuỗi biển do dataset cung cấp. Đánh giá gồm mọi ảnh validation đã chọn, kể cả ca không tách được ký tự. Đây là Recognition trên crop, chưa phải kết quả tìm biển trong ảnh xe.')
                mask_labels = {'baseline': 'SVM + Otsu', 'clahe': 'SVM + CLAHE/Otsu',
                               'adaptive': 'SVM + Adaptive', 'proposed': 'SVM + CLAHE/Adaptive'}
                st.dataframe([{'Phương pháp': mask_labels.get(item['method'], item['method']), 'Số biển': item['summary']['ground_truth'],
                               'Full Plate Accuracy': f"{item['summary']['plate_exact_match']:.2%}",
                               'CER': f"{item['summary']['character_error_rate']:.2%}",
                               'ms/biển': round(item['summary']['mean_ms'], 2)} for item in plate_scores], hide_index=True)
                unseen = metadata.get('automatic_training', {}).get('validation_unseen_characters', [])
                if unseen:
                    st.warning(f"Validation có ký tự chưa có mẫu train: {', '.join(unseen)}. Các mẫu này vẫn được tính lỗi.")
            st.caption(f"Bộ giải: {metadata.get('solver', 'xem metadata')} · số vòng lặp: {metadata.get('solver_iterations', 'chưa ghi')}. Báo cáo chưa ghi lịch sử loss theo vòng lặp; chỉ hiển thị số đo thực tế.")
        evaluation_path = st.text_input('File đánh giá ký tự JSON (nếu đã chạy)', str(ROOT / 'results' / 'character_scores.json'))
        score_path = Path(evaluation_path).expanduser()
        if not score_path.is_absolute():
            score_path = ROOT / score_path
        evaluation = read_report(score_path)
        if evaluation is not None:
            if evaluation.get('model_sha256') != digest:
                st.warning('File đánh giá thuộc model khác hoặc thiếu checksum model; không hiển thị số liệu.')
            else:
                st.caption(str(evaluation.get('scope', 'Đánh giá ký tự có nhãn; cần kiểm tra split dữ liệu.')))
                show_classification_scores('file đánh giá', evaluation)


def show_training_preparation(workspace=ROOT):
    workspace = Path(workspace)
    with st.expander('Huấn luyện Baseline HOG + SVM (tùy chọn)', expanded=not (workspace / 'models/characters.joblib').is_file()):
        st.caption('Luồng này huấn luyện Baseline từ wirqhuy-ocr, không cần duyệt từng ảnh. Proposed dùng model pretrained có sẵn; không có bước fine-tune YOLO/OCR trong ứng dụng.')
        columns = st.columns(2)
        train_count = int(columns[0].number_input('Số ảnh train tối đa', 100, 10000, 3000, step=100, key='auto_train_count'))
        validation_count = int(columns[1].number_input('Số ảnh validation', 10, 2000, 200, step=10, key='auto_validation_count'))
        if st.button('Chuẩn bị dữ liệu và train tự động', type='primary', key='train_automatic'):
            try:
                status = st.empty()
                with st.spinner('Đang chuẩn bị, train và đánh giá…'):
                    train_automatic(SimpleNamespace(workspace=workspace, source=None, train_plates=train_count,
                                                     validation_plates=validation_count, seed=42,
                                                     output='models/characters.joblib'), progress=status.info)
                st.session_state['new_model_path'] = str(workspace / 'models' / 'characters.joblib')
                st.session_state['training_finished'] = True
                st.rerun()
            except (ValueError, OSError, KeyError, TypeError, cv2.error) as error:
                st.error(f'Chưa train được: {error}')
        audit = read_report(workspace / 'data' / 'automatic' / 'audit.json')
        if audit:
            st.dataframe([{'Ảnh train đã thử': audit['train_candidates'],
                           'Biển giữ lại': audit['train_plates_retained'],
                           'Glyph tự gán nhãn': audit['train_unique_glyphs'],
                           'Ảnh validation': audit['validation_images']}], hide_index=True)
            st.caption('Nhãn ký tự tự sinh vẫn là chưa xác nhận. Chỉ train được lọc theo chất lượng; validation không lọc theo kết quả phân đoạn. Chưa đo test.')
            examples = audit.get('examples', [])
            if examples:
                number = st.selectbox('Xem mẫu nhãn train tự động (tùy chọn)', range(len(examples)),
                                      format_func=lambda index: examples[index]['text'], key='auto_label_example')
                example = examples[number]
                plate = read_image(workspace / 'data' / 'automatic' / example['image'])
                st.image(plate, channels='BGR', caption=f"{example['text']} · gán nhãn bằng {example['alignment_method']} · chưa duyệt", width=400)
                crops = [plate[item['bbox'][1]:item['bbox'][3], item['bbox'][0]:item['bbox'][2]]
                         for item in example['characters']]
                st.image(crops, channels='BGR', caption=[item['label'] for item in example['characters']], width=50)
        if st.checkbox('Mở luồng gán nhãn thủ công riêng (tùy chọn)', key='open_manual_review'):
            show_manual_review(workspace)


def show_manual_review(workspace=ROOT):
    workspace = Path(workspace)
    queue_path = workspace / 'data' / 'labeling' / 'review.json'
    config_path = workspace / 'configs' / 'default.json'
    with st.expander('Chuẩn bị dữ liệu và train HOG + SVM'):
        st.caption('Dùng crop wirqhuy-ocr → kiểm tra từng ký tự → train và đánh giá trên validation. Nhãn gợi ý chưa được dùng để train.')
        if not st.toggle('Mở công cụ gán nhãn và huấn luyện', key='training_tools_open'):
            return
        try:
            state = read_review(queue_path)
            columns = st.columns(2)
            train_count = int(columns[0].number_input('Số ảnh train cần chuẩn bị', 1, 2000, 200, key='prepare_train_count'))
            validation_count = int(columns[1].number_input('Số ảnh validation cần chuẩn bị', 1, 2000, 50, key='prepare_validation_count'))
            if st.button('Chuẩn bị / bổ sung ảnh để gán nhãn', key='prepare_glyphs'):
                with st.spinner('Đang cắt biển và tạo gợi ý ký tự…'):
                    state = prepare_review(workspace, train_count, validation_count)
                st.success('Đã chuẩn bị ảnh. Các nhãn đã xác nhận trước đó được giữ lại.')
            statistics = review_statistics(state)
            st.dataframe([{'Tập': split, 'Ảnh đã chuẩn bị': item['plates'], 'Ảnh đã duyệt': item['accepted'],
                           'Ảnh bỏ qua': item['skipped'], 'Glyph đã duyệt': item['characters']}
                          for split, item in statistics.items()], hide_index=True)
            records = state['records']
            if not records:
                st.info('Bấm Chuẩn bị / bổ sung ảnh để bắt đầu. Chưa có nhãn ký tự đã xác nhận.')
                return
            filters = st.columns(2)
            split = filters[0].selectbox('Tập cần gán nhãn', ['train', 'validation'], key='review_split')
            status_label = filters[1].selectbox('Trạng thái nhãn', ['Chưa duyệt', 'Đã duyệt', 'Đã bỏ qua'], key='review_status')
            status = {'Chưa duyệt': 'pending', 'Đã duyệt': 'accepted', 'Đã bỏ qua': 'skipped'}[status_label]
            candidates = [record for record in records if record['split'] == split and record['status'] == status]
            if candidates:
                by_id = {record['id']: record for record in candidates}
                identifier = st.selectbox('Ảnh biển cần kiểm tra', list(by_id),
                                          format_func=lambda value: f"{by_id[value]['source_subset']} · {by_id[value]['text']} · {list(by_id).index(value) + 1}/{len(by_id)}",
                                          key='review_plate')
                record = by_id[identifier]
                plate = read_image(queue_path.parent / record['image'])
                st.caption(f"Nhãn nguồn: {record['source_text']} · Kích thước crop: {plate.shape[1]} × {plate.shape[0]} pixel. Tọa độ tính trên crop gốc, x sang phải, y xuống dưới.")
                st.image(plate, channels='BGR', caption='Crop biển từ box có sẵn, chưa nắn phối cảnh', width=500)
                if st.button('Thử gợi ý tách bằng Proposed', disabled=status == 'accepted', key='resegment_glyphs'):
                    save_review(queue_path, identifier, config_path=config_path, proposal_method='proposed')
                    st.rerun()
                revision = record.get('revision', 0)
                table = [{'x1': item['bbox'][0], 'y1': item['bbox'][1], 'x2': item['bbox'][2],
                          'y2': item['bbox'][3], 'label': item['label']} for item in record['characters']]
                if not table:
                    table = [{'x1': 0, 'y1': 0, 'x2': 1, 'y2': 1, 'label': ''}]
                text = st.text_input('Chuỗi biển đã kiểm tra', record['text'], key=f'plate_text_{identifier}_{revision}')
                st.caption('Sửa tọa độ/nhãn trong bảng; thêm dòng cho chữ bị thiếu, chọn và xóa dòng cho viền hoặc dấu chấm. Khi số ô không khớp chuỗi, nhãn gợi ý để trống.')
                edited = st.data_editor(table, num_rows='dynamic', hide_index=True,
                                        column_config={**{name: st.column_config.NumberColumn(name, min_value=0, step=1, required=True)
                                                         for name in ['x1', 'y1', 'x2', 'y2']},
                                                       'label': st.column_config.TextColumn('Ký tự', max_chars=1, required=True)},
                                        key=f'glyph_editor_{identifier}_{revision}')
                characters = [{'bbox': [row.get(name) for name in ['x1', 'y1', 'x2', 'y2']],
                               'label': row.get('label') or ''} for row in edited]
                overlay, crops, captions = plate.copy(), [], []
                for index, item in enumerate(characters):
                    try:
                        left, top, right, bottom = [int(value) for value in item['bbox']]
                        if not (0 <= left < right <= plate.shape[1] and 0 <= top < bottom <= plate.shape[0]):
                            continue
                        cv2.rectangle(overlay, (left, top), (right - 1, bottom - 1), (0, 180, 0), 1)
                        cv2.putText(overlay, str(index + 1), (left, max(8, top)), cv2.FONT_HERSHEY_SIMPLEX, .3, (0, 0, 255), 1)
                        crops.append(plate[top:bottom, left:right])
                        captions.append(f"{index + 1}: {item['label'] or '?'}")
                    except (ValueError, TypeError, OverflowError):
                        continue
                st.image(overlay, channels='BGR', caption='Khung ký tự đang chỉnh sửa', width=500)
                mask, _ = prepare_mask(plate, config_for(record['proposal_method'], config_path))
                st.image(mask, caption='Mask gợi ý phân đoạn, chưa phải nhãn chuẩn', width=500)
                if crops:
                    st.image(crops, caption=captions, channels='BGR', width=65)
                token = hashlib.sha256(json.dumps([characters, text], sort_keys=True).encode()).hexdigest()
                confirmation_key = f'confirm_glyphs_{identifier}_{revision}'
                if st.session_state.get('review_draft_token') != token:
                    st.session_state[confirmation_key] = False
                    st.session_state['review_draft_token'] = token
                confirmed = st.checkbox('Tôi đã kiểm tra từng ô: đúng một ký tự, đúng nhãn, đủ ký tự và đúng thứ tự đọc.', key=confirmation_key)
                buttons = st.columns(2)
                if buttons[0].button('Lưu nhãn đã xác nhận', disabled=not confirmed, key='save_glyph_review'):
                    save_review(queue_path, identifier, characters, text, confirmed, config_path=config_path)
                    st.rerun()
                if buttons[1].button('Bỏ qua ảnh này', key='skip_glyph_review'):
                    save_review(queue_path, identifier, skip=True)
                    st.rerun()
            else:
                st.info('Không có ảnh ở trạng thái này. Có thể chọn tập hoặc trạng thái khác.')

            train_classes = statistics['train']['class_counts']
            validation_classes = statistics['validation']['class_counts']
            if train_classes:
                st.dataframe([{'Ký tự': label, 'Train': train_classes.get(label, 0),
                               'Validation': validation_classes.get(label, 0)}
                              for label in sorted(set(train_classes) | set(validation_classes))], hide_index=True)
            unseen = sorted(set(validation_classes) - set(train_classes))
            if unseen:
                st.warning(f"Validation có lớp chưa có mẫu train: {', '.join(unseen)}. Bổ sung ảnh train hoặc chấp nhận và báo lỗi lớp chưa học; không chuyển ảnh validation sang train.")
            ready = len(train_classes) >= 2 and statistics['validation']['accepted'] > 0
            st.caption('Chỉ dùng nhãn đã duyệt. Cần ít nhất hai lớp train và một ảnh validation đã duyệt để bật nút train; đây chỉ là điều kiện chạy, không bảo đảm chất lượng. Test chưa được sử dụng.')
            if st.button('Train HOG + SVM từ nhãn đã duyệt', disabled=not ready, key='train_reviewed_glyphs'):
                model_path = workspace / 'models' / 'characters.joblib'
                with st.spinner('Đang trích HOG, fit SVM và đo train/validation…'):
                    train(SimpleNamespace(glyph_manifest=queue_path.parent / 'glyph_train.json', characters=None,
                                          config=config_path, classifier='svm', white_foreground=False,
                                          validation_glyph_manifest=queue_path.parent / 'glyph_validation.json',
                                          output=str(model_path), data_kind='real'))
                st.session_state['new_model_path'] = str(model_path)
                st.session_state['training_finished'] = True
                st.rerun()
        except (ValueError, OSError, KeyError, TypeError, cv2.error) as error:
            st.error(f'Chưa thực hiện được: {error}')


def show_research(model_path, classifier, workspace=ROOT):
    workspace = Path(workspace)
    with st.expander('Thực nghiệm · so sánh, ablation và kiểm chứng Otsu'):
        st.caption('wirqhuy-ocr · validation · Nhận dạng trên crop biển')
        scope = 'crop'
        manifest = workspace / 'data/ocr/validation.json'
        directory = workspace / 'results/research' / scope
        count = int(st.number_input('Số ảnh thực nghiệm', 1, 1000, 10, key='research_image_count'))
        if st.button('Chạy so sánh và ablation', disabled=classifier is None or not manifest.is_file(), key='run_research'):
            try:
                status = st.empty()
                with st.spinner('Đang đo từng phương pháp độc lập…'):
                    run_study(manifest, model_path, classifier, get_pretrained(workspace), workspace,
                              directory, scope=scope, limit=count, progress=status.info)
                st.success('Đã lưu kết quả thực nghiệm.')
            except (ValueError, OSError, ImportError, RuntimeError, cv2.error) as error:
                st.error(f'Không chạy được thực nghiệm: {error}')
        report = read_report(directory / 'summary.json')
        if report:
            st.caption(f"Kết quả trên {report['selected_images']} crop biển")
            if model_path.is_file() and report['baseline_model_sha256'] != model_fingerprint(str(model_path), model_path.stat().st_mtime_ns, model_path.stat().st_size):
                st.warning('Kết quả thuộc model Baseline khác. Hãy chạy lại thực nghiệm.')
            def percent(value):
                return '—' if value is None else f'{value:.2%}'
            result_rows = {item['method']: {'Phương pháp': METHOD_LABELS[item['method']],
                                           'Character Accuracy': percent(item['summary']['character_accuracy']),
                                           'CER': percent(item['summary']['character_error_rate']),
                                           'Full Plate Accuracy': percent(item['summary']['plate_exact_match']),
                                           'ms/ảnh': round(item['summary']['mean_ms'], 2)}
                           for item in report['reports']}
            st.dataframe([result_rows[method] for method in ('classical', 'pretrained_full')
                          if method in result_rows], hide_index=True)
            ablation_methods = [method for method in result_rows if method not in ('classical', 'pretrained_full')]
            if ablation_methods and st.toggle('Chi tiết ablation', key='show_ablation_details'):
                reference_rows = [result_rows['pretrained_full']] if 'pretrained_full' in result_rows else []
                st.dataframe(reference_rows + [result_rows[method] for method in ablation_methods], hide_index=True)
            if not report['leakage_checks'].get('available'):
                st.warning('Chưa xác minh được dữ liệu train của model Baseline.')
            st.download_button('Tải toàn bộ kết quả CSV', (directory / 'summary.csv').read_bytes(),
                               file_name=f'so_sanh_{scope}.csv', mime='text/csv', key='download_study_csv')
        st.divider()
        repeats = int(st.number_input('Số lần đo thời gian Otsu trên mỗi crop', 10, 1000, 50, key='otsu_repeats'))
        if st.button('Kiểm chứng Otsu NumPy với OpenCV', disabled=not manifest.is_file(), key='verify_otsu'):
            try:
                with st.spinner('Đang so ngưỡng, ảnh nhị phân và thời gian…'):
                    benchmark_otsu(manifest, directory, limit=min(count, 5), repeats=repeats)
            except (ValueError, OSError, cv2.error) as error:
                st.error(f'Không kiểm chứng được Otsu: {error}')
        verification = read_report(directory / 'otsu.json')
        if verification:
            st.write(f"Ngưỡng khớp: {verification['matching_thresholds']}/{verification['plates']} · Mask khớp: {verification['matching_masks']}/{verification['plates']}")
            st.dataframe([{'Ảnh': Path(item['image']).name,
                           'Ngưỡng NumPy': item['threshold_numpy'],
                           'Ngưỡng OpenCV': item['threshold_opencv'],
                           'Pixel khác nhau': item['different_pixels'],
                           'NumPy (ms, median)': round(item['numpy_median_ms'], 4),
                           'OpenCV (ms, median)': round(item['opencv_median_ms'], 4)}
                          for item in verification['records']], hide_index=True)
            st.download_button('Tải kiểm chứng Otsu CSV', (directory / 'otsu.csv').read_bytes(),
                               file_name='kiem_chung_otsu.csv', mime='text/csv', key='download_otsu')


def show_pretrained_steps(predictions, debug, crop_input, image):
    if not crop_input:
        st.subheader('Giai đoạn 1 · YOLO tìm biển')
        detector_input, detector_output = st.columns(2)
        with detector_input:
            show_step('Ảnh letterbox thực tế đưa vào detector 640 × 640', debug['detector_input'])
        with detector_output:
            regions = []
            for index, item in enumerate(predictions):
                confidence = item.get('detection_confidence')
                label = f'#{index + 1}'
                if confidence is not None:
                    label += f' ({confidence:.1%})'
                regions.append({'bbox': item['bbox'], 'text': label})
            show_step('Vùng biển YOLO xác định trên ảnh gốc', annotate(image, regions))
        if predictions:
            st.caption(f'Tìm được {len(predictions)} vùng biển. Khung xanh và số vùng là kết quả Detection, '
                       'chưa phải kết quả đọc chữ. Điểm YOLO không phải accuracy đo trên dataset.')
        else:
            st.info('YOLO chưa tìm thấy vùng biển trong ảnh này.')
    else:
        st.caption('Ảnh đã là crop biển; đọc trực tiếp bằng OCR, không chạy detector.')
    for index, item in enumerate(predictions):
        st.subheader(f'Giai đoạn 2 · OCR vùng {index + 1}')
        names = [('plate_original', 'Crop biển đầu vào'), ('plate', 'Ảnh resize giữ tỷ lệ')]
        columns = st.columns(2)
        for column, (key, label) in zip(columns, names):
            with column:
                show_step(label, item[key])
        steps = {'luminance': 'Tách kênh Y', 'equalized': 'Cân bằng histogram',
                 'binary': 'Otsu NumPy', 'closing': 'Closing 3 × 3',
                 'ocr_processed': 'Ảnh tiền xử lý cho OCR', 'ocr_lines': 'Các vùng dòng chữ OCR đã phát hiện'}
        visible_steps = [(key, label) for key, label in steps.items() if key in item['debug']]
        for start in range(0, len(visible_steps), 3):
            for column, (key, label) in zip(st.columns(3), visible_steps[start:start + 3]):
                with column:
                    show_step(label, item['debug'][key])
        if 'threshold' in item['debug']:
            st.caption(f"Ngưỡng: {item['debug']['threshold']} · {item['debug']['threshold_algorithm']}")
        st.dataframe([{'Đầu vào': 'Ảnh màu', 'OCR': item['debug']['raw_prediction']},
                      {'Đầu vào': 'Ảnh tiền xử lý', 'OCR': item['debug'].get('enhanced_prediction')}], hide_index=True)
        st.write('Nguồn kết quả:', 'Ảnh tiền xử lý' if item['used_preprocessing'] else 'Ảnh màu')
        st.write('Biển số:', item['text'] or 'Chưa đọc được')
        if item['text'] and not item['accepted']:
            st.warning('Chuỗi cần kiểm tra vì điểm OCR hoặc định dạng chưa đạt quy tắc. Chuỗi vẫn được giữ trong đánh giá.')


def show_classical_steps(image, predictions, debug, config, crop_input):
    with st.expander('Từng bước xử lý ảnh', expanded=True):
        if crop_input:
            st.caption('Đọc trực tiếp crop người dùng cung cấp; không thực hiện Detection trên ảnh này.')
        else:
            st.subheader('Giai đoạn 1 · Tìm vùng biển số')
        names = {} if crop_input else {'gray': '1. Chuyển sang ảnh xám', 'gaussian': '2. Lọc nhiễu Gaussian', 'sobel': '3a. Phát hiện biên Sobel',
                 'detection_threshold': '4a. Otsu trên biên Sobel',
                 'blackhat': '3b. Black-hat làm nổi nét chữ tối', 'text_threshold': '4b. Otsu trên Black-hat',
                 'morphology_long': '5a. Closing nhánh Sobel cho biển dài',
                 'morphology_square': '5b. Closing nhánh Sobel cho biển gần vuông',
                 'morphology_text_long': '5c. Closing nhánh Black-hat cho biển dài',
                 'morphology_text_square': '5d. Closing nhánh Black-hat cho biển gần vuông',
                 'contours': '6. Vùng qua kiểm tra cấu trúc chữ và chỉnh khung'}
        if not crop_input:
            st.caption('Sobel và Black-hat là hai nhánh tạo ứng viên. Các kernel closing được thử theo nhiều kích thước; bên dưới là các mask đại diện thực tế.')
        columns = st.columns(3)
        for index, (key, label) in enumerate(names.items()):
            with columns[index % 3]:
                show_step(label, debug[key])
        if not crop_input:
            detection_regions = [{'bbox': item['bbox'], 'text': f'#{index + 1}'} for index, item in enumerate(predictions)]
            show_step('7. Các vùng biển số sau lọc trùng', annotate(image, detection_regions))
        if not crop_input and 'proposal_count' in debug:
            st.caption(f"{debug['proposal_count']} vùng sơ bộ → {debug['validated_count']} vùng qua kiểm tra cấu trúc chữ → {len(predictions)} vùng sau lọc trùng. Điểm xếp hạng hình học không phải xác suất.")
        for index, item in enumerate(predictions):
            st.subheader(f'Giai đoạn 2 · Đọc vùng {index + 1}')
            columns = st.columns(3)
            with columns[0]:
                show_step('8. Cắt vùng biển số', item['plate_original'])
            with columns[1]:
                show_step('9. Hiệu chỉnh phối cảnh' if item['rectified'] else '9. Giữ crop gốc vì chưa có góc hợp lệ', item['plate'])
            with columns[2]:
                show_step('10. Ảnh xám và resize giữ tỷ lệ', item['debug']['recognition_gray'])
            show_step('Chuẩn hóa chữ sáng/nền tối' if item.get('polarity_inverted') else 'Giữ chiều sáng/tối của chữ', item['debug']['polarity_normalized_gray'])
            if 'clahe' in item['debug']:
                show_step('11. Tăng tương phản CLAHE', item['debug']['clahe'])
            else:
                st.caption('11. Baseline không dùng CLAHE.')
            raw_mask = item['debug'].get('character_mask_before_cleanup')
            if raw_mask is not None and not (raw_mask == item['mask']).all():
                show_step('12a. Mask trước khi loại nét viền dài gần mép', raw_mask)
                show_step('12b. Mask sau khi xử lý viền', item['mask'])
            else:
                show_step('12. Nhị phân hóa Adaptive Gaussian' if config.adaptive else '12. Nhị phân hóa Otsu vùng biển', item['mask'])
            source = item['debug'].get('threshold_source')
            if source:
                source_labels = {'original_mask': 'Giữ mask ban đầu có đủ vùng ký tự hợp lệ',
                                 'whole_crop': 'Otsu trên toàn crop', 'inner_crop': 'Otsu từ vùng trong crop',
                                 'adaptive': 'Ngưỡng Adaptive Gaussian'}
                st.caption(f"Cách chọn mask: {source_labels.get(source, source)}. Chọn bằng hình học vùng, không dùng chuỗi đáp án.")
                threshold = item['debug'].get('recognition_threshold')
                if threshold is not None:
                    st.caption(f'Ngưỡng Otsu NumPy: {threshold}')
            show_step('13. Tách và sắp thứ tự ký tự: hàng trên trước, trái sang phải', item['debug']['character_order'])
            if item['characters']:
                st.image(item['characters'], caption=[f'Ký tự {number + 1}' for number in range(len(item['characters']))], width=45)
                st.caption('14. Chuẩn hóa glyph vào canvas 32 × 40 trước khi trích HOG.')
                st.image([normalize_character(crop) for crop in item['characters']], width=45,
                         caption=[f'Glyph {number + 1}' for number in range(len(item['characters']))])
                selected_character = st.selectbox('15. Xem vector HOG của ký tự', range(len(item['characters'])),
                                                format_func=lambda number: f'Ký tự {number + 1}', key=f'hog_character_{index}')
                descriptor = features(item['characters'][selected_character])
                st.caption(f'Vector HOG thực tế gồm {len(descriptor)} phần tử, được đưa qua scaler và model ký tự.')
                st.line_chart(descriptor)
                guesses = item.get('predicted_characters', [])
                st.caption('16. Kết quả phân loại và ghép chuỗi')
                st.dataframe([{'Thứ tự': number + 1, 'Ký tự dự đoán': guesses[number] if number < len(guesses) else 'Chưa có model'}
                              for number in range(len(item['characters']))], hide_index=True)
                st.write('Biển số:', item['text'] or 'Chưa nhận dạng được')



def main():
    st.set_page_config(page_title='Nhận diện biển số Việt Nam', page_icon='🚘', layout='wide')
    st.title('Nhận diện biển số Việt Nam')
    st.caption('Chọn ảnh từ máy và xem kết quả nhận diện. Ảnh được xử lý tại máy.')
    controls = st.columns([3, 2])
    with controls[0]:
        uploaded = st.file_uploader('Ảnh JPG hoặc PNG', type=['jpg', 'jpeg', 'png'])
    with controls[1]:
        selection = st.selectbox('Phương pháp', ['Baseline', 'Proposed'], index=1)
        st.caption('Baseline: Sobel/contour + HOG/SVM. Proposed: YOLO + OCR pretrained và tiền xử lý Otsu NumPy.')
    input_type = st.selectbox('Loại ảnh đầu vào', ['Ảnh xe — tìm biển rồi đọc', 'Biển đã cắt — đọc trực tiếp'], key='input_type')
    crop_input = input_type.startswith('Biển đã cắt')
    method = selection.lower()
    config = config_for('baseline', ROOT / 'configs' / 'default.json')
    classifier, model_error, signature = None, None, None
    path = Path(os.environ.get('VN_ALPR_BASELINE_MODEL', str(ROOT / 'models/characters.joblib'))).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    if path.is_file():
        try:
            metadata = path.stat()
            signature = (str(path.resolve()), metadata.st_mtime_ns, metadata.st_size)
            classifier = load_model(*signature)
        except Exception:
            model_error = 'Không nạp được model. Kiểm tra định dạng và môi trường huấn luyện.'
    else:
        model_error = 'Chưa có model ký tự. Bạn vẫn có thể xem vùng ứng viên và các bước xử lý; nội dung biển số chưa được nhận dạng.'
    if model_error and method == 'baseline':
        st.warning(model_error)
    image, image_error = None, None
    raw = uploaded.getvalue() if uploaded is not None else b''
    if uploaded is not None:
        try:
            if len(raw) > 20 * 1024 * 1024:
                raise ValueError('Ảnh vượt giới hạn 20 MB.')
            image = decode_image(raw)
        except (ValueError, cv2.error):
            image_error = 'Không đọc được ảnh. Hãy chọn file JPG/PNG hợp lệ, tối đa 20 MB và 40 megapixel.'
            st.error(image_error)

    try:
        pretrained_signature = [(str(item), item.stat().st_mtime_ns, item.stat().st_size) for item in model_paths(ROOT / 'models/pretrained')]
    except FileNotFoundError:
        pretrained_signature = None
    pipeline_revision = (ROOT / 'src/pipeline.py').stat().st_mtime_ns
    fingerprint = hashlib.sha256(raw + json.dumps([method, signature, pretrained_signature, asdict(config), crop_input, pipeline_revision], sort_keys=True).encode()).hexdigest()
    if st.session_state.get('request_fingerprint') != fingerprint:
        st.session_state.pop('plate_result', None)
        st.session_state['request_fingerprint'] = fingerprint
    if st.button('Nhận diện', type='primary', disabled=image is None):
        try:
            with st.spinner('Đang xử lý ảnh…'):
                if method == 'proposed':
                    predictions, debug, elapsed = get_pretrained().recognize(image, 'pretrained_full', crop_input=crop_input)
                elif crop_input:
                    item = recognize_plate(image, config, classifier)
                    predictions = [{**item, 'bbox': [0, 0, image.shape[1], image.shape[0]], 'candidate_id': 0}]
                    elapsed = item['elapsed_ms']
                    debug = {'timing': {'detection_ms': 0.0, 'recognition_ms': elapsed}}
                else:
                    predictions, debug, elapsed = recognize(image, config, classifier)
                st.session_state['plate_result'] = (predictions, debug, elapsed)
        except (ValueError, OSError, ImportError, RuntimeError, cv2.error, MemoryError) as error:
            st.session_state.pop('plate_result', None)
            st.error(f'Không xử lý được ảnh: {error}')

    show_research(path, classifier)

    if image is None:
        if not image_error:
            st.info('Import một ảnh để bắt đầu.')
        return

    result = st.session_state.get('plate_result')
    left, right = st.columns(2)
    with left:
        show_step('Ảnh gốc', image)
    if result is None:
        with right:
            st.info('Bấm Nhận diện để xem kết quả.')
        return
    predictions, debug, elapsed = result
    with right:
        show_step('Ảnh kết quả', annotate(image, predictions))
    st.metric('Thời gian xử lý', f'{elapsed:.1f} ms')
    if not predictions:
        st.info('Không tìm thấy vùng ứng viên biển số trong ảnh.')
    else:
        if method == 'proposed':
            st.dataframe([{'Vùng': index + 1, 'Biển số': item['text'] or 'Chưa đọc được',
                           'Điểm OCR': round(item['confidence'], 3),
                           'Đầu vào OCR được chọn': 'Tiền xử lý' if item['used_preprocessing'] else 'Ảnh màu'}
                          for index, item in enumerate(predictions)], hide_index=True)
        else:
            st.dataframe([{'Vùng': index + 1, 'Biển số': item['text'] or 'Chưa đọc được',
                           'Số ký tự tách được': item['character_count'],
                           'Nắn phối cảnh': 'Đã nắn theo góc ước lượng' if item['rectified'] else 'Dùng crop gốc'}
                          for index, item in enumerate(predictions)], hide_index=True)

    if method == 'proposed':
        with st.expander('Từng bước xử lý ảnh', expanded=True):
            show_pretrained_steps(predictions, debug, crop_input, image)
    else:
        show_classical_steps(image, predictions, debug, config, crop_input)

    output = {'method': method, 'recognition_available': method == 'proposed' or classifier is not None,
              'input_kind': 'plate_crop' if crop_input else 'vehicle_image',
              'elapsed_ms': elapsed, 'timing': debug['timing'],
              'plates': [serializable_prediction(item) for item in predictions]}
    st.download_button('Tải kết quả JSON', json.dumps(output, ensure_ascii=False, indent=2),
                       file_name='bien_so.json', mime='application/json')


if __name__ == '__main__':
    main()
