"""Build the CSCI 441/541 final report from the IEEE Word conference template.

    python docs/report/build_report.py --template ~/Downloads/IEEE_Word_conference-template-letter.docx

All numbers in tables are read from docs/gallery_ablation_results/*/summary.yaml (copies of the
generated metrics), so the report cannot drift from the experiment outputs.
"""

import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import zipfile
from xml.sax.saxutils import escape
import yaml

HERE = Path(__file__).resolve().parent
REID = HERE.parents[1]
FIG = REID / 'docs/figures/gallery_ablation'
RES = REID / 'docs/gallery_ablation_results'
OUT = HERE / 'Graf_Brown_CSCI541_Final_Report.docx'

PT = 12700          # EMU per point
COL_W = 252 * PT    # one IEEE column (3.5 in)
FULL_W = 522 * PT   # both columns

# ----------------------------------------------------------------------------- references
REFS = {
    'mots': 'P. Voigtlaender, M. Krause, A. Osep, J. Luiten, B. B. G. Sekar, A. Geiger, and B. Leibe, “MOTS: Multi-object tracking and segmentation,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2019, pp. 7942–7951.',
    'kitti': 'A. Geiger, P. Lenz, and R. Urtasun, “Are we ready for autonomous driving? The KITTI vision benchmark suite,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2012, pp. 3354–3361.',
    'deepsort': 'N. Wojke, A. Bewley, and D. Paulus, “Simple online and realtime tracking with a deep association metric,” in <i>Proc. IEEE Int. Conf. Image Process. (ICIP)</i>, 2017, pp. 3645–3649.',
    'tracktor': 'P. Bergmann, T. Meinhardt, and L. Leal-Taixé, “Tracking without bells and whistles,” in <i>Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)</i>, 2019, pp. 941–951.',
    'mcbyte': 'T. Stanczyk, S. Yoon, and F. Bremond, “Training-free long-term multi-object tracking for sports video analytics,” arXiv:2608.15688, 2026.',
    'codetr': 'Z. Zong, G. Song, and Y. Liu, “DETRs with collaborative hybrid assignments training,” in <i>Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)</i>, 2023, pp. 6748–6758.',
    'refinemask': 'G. Zhang, X. Lu, J. Tan, J. Li, Z. Zhang, Q. Li, and X. Hu, “RefineMask: Towards high-quality instance segmentation with fine-grained features,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2021, pp. 6861–6869.',
    'sort': 'A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple online and realtime tracking,” in <i>Proc. IEEE Int. Conf. Image Process. (ICIP)</i>, 2016, pp. 3464–3468.',
    'kalman': 'R. E. Kalman, “A new approach to linear filtering and prediction problems,” <i>J. Basic Eng.</i>, vol. 82, no. 1, pp. 35–45, 1960.',
    'hungarian': 'H. W. Kuhn, “The Hungarian method for the assignment problem,” <i>Naval Res. Logist. Quart.</i>, vol. 2, no. 1–2, pp. 83–97, 1955.',
    'bytetrack': 'Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu, and X. Wang, “ByteTrack: Multi-object tracking by associating every detection box,” in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2022, pp. 1–21.',
    'fairmot': 'Y. Zhang, C. Wang, X. Wang, W. Zeng, and W. Liu, “FairMOT: On the fairness of detection and re-identification in multiple object tracking,” <i>Int. J. Comput. Vis.</i>, vol. 129, no. 11, pp. 3069–3087, 2021.',
    'botsort': 'N. Aharon, R. Orfaig, and B.-Z. Bobrovsky, “BoT-SORT: Robust associations multi-pedestrian tracking,” arXiv:2206.14651, 2022.',
    'strongsort': 'Y. Du, Z. Zhao, Y. Song, Y. Zhao, F. Su, T. Gong, and H. Meng, “StrongSORT: Make DeepSORT great again,” <i>IEEE Trans. Multimedia</i>, vol. 25, pp. 8725–8737, 2023.',
    'sam2': 'N. Ravi <i>et al.</i>, “SAM 2: Segment anything in images and videos,” arXiv:2408.00714, 2024.',
    'cutie': 'H. K. Cheng, S. W. Oh, B. Price, J.-Y. Lee, and A. Schwing, “Putting the object back into video object segmentation,” in <i>Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2024, pp. 3151–3161.',
    'edgetam': 'C. Zhou <i>et al.</i>, “EdgeTAM: On-device track anything model,” arXiv:2501.07256, 2025.',
    'triplet': 'A. Hermans, L. Beyer, and B. Leibe, “In defense of the triplet loss for person re-identification,” arXiv:1703.07737, 2017.',
    'vrai': 'P. Wang, B. Jiao, L. Yang, Y. Yang, S. Zhang, W. Wei, and Y. Zhang, “Vehicle re-identification in aerial imagery: Dataset and approach,” in <i>Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)</i>, 2019, pp. 460–469.',
    'vit': 'A. Dosovitskiy <i>et al.</i>, “An image is worth 16×16 words: Transformers for image recognition at scale,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2021.',
    'coco': 'T.-Y. Lin <i>et al.</i>, “Microsoft COCO: Common objects in context,” in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2014, pp. 740–755.',
    'rfdetr': 'I. Robinson <i>et al.</i>, “RF-DETR: Neural architecture search for real-time detection transformers,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2026.',
    'motsrcnn': 'A. S. Unde and R. M. Rameshan, “MOTS R-CNN: Cosine-margin-triplet loss for multi-object tracking,” arXiv:2102.03512, 2021.',
    'motsfusion': 'J. Luiten, T. Fischer, and B. Leibe, “Track to reconstruct and reconstruct to track,” <i>IEEE Robot. Autom. Lett.</i>, vol. 5, no. 2, pp. 1803–1810, 2020.',
    'pointtrack': 'Z. Xu, W. Zhang, X. Tan, W. Yang, H. Huang, S. Wen, E. Ding, and L. Huang, “Segment as points for efficient online multi-object tracking and segmentation,” in <i>Proc. Eur. Conf. Comput. Vis. (ECCV)</i>, 2020.',
    'pointtrackpp': 'Z. Xu, W. Zhang, X. Tan, W. Yang, X. Su, Y. Yuan, H. Zhang, S. Wen, E. Ding, and L. Huang, “PointTrack++ for effective online multi-object tracking and segmentation,” arXiv:2007.01549, 2020.',
    'hota': 'J. Luiten, A. Ošep, P. Dendorfer, P. Torr, A. Geiger, L. Leal-Taixé, and B. Leibe, “HOTA: A higher order metric for evaluating multi-object tracking,” <i>Int. J. Comput. Vis.</i>, vol. 129, no. 2, pp. 548–578, 2021.',
    'idf1': 'E. Ristani, F. Solera, R. Zou, R. Cucchiara, and C. Tomasi, “Performance measures and a data set for multi-target, multi-camera tracking,” in <i>Proc. Eur. Conf. Comput. Vis. Workshops</i>, 2016, pp. 17–35.',
    'clear': 'K. Bernardin and R. Stiefelhagen, “Evaluating multiple object tracking performance: The CLEAR MOT metrics,” <i>EURASIP J. Image Video Process.</i>, vol. 2008, Art. no. 246309, 2008.',
    'trackeval': 'J. Luiten and A. Hoffhues, “TrackEval,” GitHub repository, 2020. [Online]. Available: https://github.com/JonathonLuiten/TrackEval',
    'wilson': 'E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” <i>J. Amer. Statist. Assoc.</i>, vol. 22, no. 158, pp. 209–212, 1927.',
    'mcnemar': 'Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153–157, 1947.',
}
# Published KITTI MOTS validation results, cars, copied from each paper's own table:
#   TrackR-CNN: sMOTSA/MOTSA from Voigtlaender et al. (arXiv v2) Table 2; IDS 93 from Unde & Rameshan Table 1
#   and Xu et al. (PointTrack) Table 2.  MOTS R-CNN: Unde & Rameshan Table 1.  MOTSFusion (TrackR-CNN
#   detections + BB2SegNet) and PointTrack: Xu et al. Table 2.  PointTrack++: Xu et al. (PointTrack++) Table 1.
PUBLISHED = [  # (method, citation key, detector / extra cues, sMOTSA, MOTSA, IDS)
    ('TrackR-CNN', 'mots', 'Mask R-CNN', '76.2', '87.8', '93'),
    ('MOTS R-CNN', 'motsrcnn', 'Mask R-CNN', '78.2', '90.1', '35'),
    ('MOTSFusion', 'motsfusion', 'TrackR-CNN + depth', '82.6', '90.2', '51'),
    ('PointTrack', 'pointtrack', 'SpatialEmb.', '85.5', '94.9', '22'),
    ('PointTrack++', 'pointtrackpp', 'SpatialEmb.', '86.8', '96.0', '17'),
]


def trackeval(path):
    head, values = (RES / path).read_text().split('\n')[:2]
    return dict(zip(head.split(), map(float, values.split())))


ORDER = []


def cite(keys):
    nums = []
    for key in keys.split(','):
        key = key.strip()
        if key not in REFS:
            raise KeyError(key)
        if key not in ORDER:
            ORDER.append(key)
        nums.append(ORDER.index(key) + 1)
    nums.sort()
    return '[' + '], ['.join(map(str, nums)) + ']'


# ----------------------------------------------------------------------------- inline markup
def runs(text, size=None, italic_all=False):
    """Minimal markup: *italic*, **bold**, {cite,keys}, <i>..</i> (references)."""
    text = re.sub(r'\{([a-z0-9_, ]+)\}', lambda m: cite(m.group(1)), text)
    out = []
    tokens = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*|<i>[^<]+</i>)', text)
    for tok in tokens:
        if not tok:
            continue
        bold = tok.startswith('**')
        ital = italic_all or (tok.startswith('*') and not bold) or tok.startswith('<i>')
        body = tok[2:-2] if bold else tok[1:-1] if tok.startswith('*') else tok[3:-4] if tok.startswith('<i>') else tok
        rpr = ''
        if bold:
            rpr += '<w:b/><w:bCs/>'
        if ital:
            rpr += '<w:i/><w:iCs/>'
        if size:
            rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
        out.append(f'<w:r>{f"<w:rPr>{rpr}</w:rPr>" if rpr else ""}<w:t xml:space="preserve">{escape(body)}</w:t></w:r>')
    return ''.join(out)


def para(text, style='BodyText', extra_ppr='', size=None):
    return f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{extra_ppr}</w:pPr>{runs(text, size)}</w:p>'


def H1(t): return para(t, 'Heading1')
def H2(t): return para(t, 'Heading2')
def H5(t): return para(t, 'Heading5', '<w:keepNext/>')
def P(t): return para(t)


def bullets(items):
    return ''.join(para(i, 'bulletlist') for i in items)


# ----------------------------------------------------------------------------- figures/tables
MEDIA = []


def _size(path):
    data = path.read_bytes()
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        return struct.unpack('>II', data[16:24])
    i = 2
    while i < len(data):
        marker, length = data[i + 1], struct.unpack('>H', data[i + 2:i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack('>HH', data[i + 5:i + 9])
            return w, h
        i += 2 + length
    raise ValueError(path)


def figure(path, caption, width=COL_W):
    w, h = _size(path)
    cx, cy = width, int(width * h / w)
    rid = f'rIdImg{len(MEDIA) + 1}'
    name = f'image{len(MEDIA) + 1}{path.suffix}'
    MEDIA.append((rid, name, path))
    n = len(MEDIA)
    drawing = (
        f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{100 + n}" name="Figure {n}"/>'
        '<a:graphic xmlns:a="http://purl.oclc.org/ooxml/drawingml/main">'
        '<a:graphicData uri="http://purl.oclc.org/ooxml/drawingml/picture">'
        '<pic:pic xmlns:pic="http://purl.oclc.org/ooxml/drawingml/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    img = f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="6pt" w:after="0pt"/><w:jc w:val="center"/></w:pPr>{drawing}</w:p>'
    return img + para(caption, 'figurecaption')


def table(caption, rows, widths, header_rows=1, note=None, left_cols=1):
    """rows: list of lists of strings; widths in points."""
    grid = ''.join(f'<w:gridCol w:w="{int(wd * 20)}"/>' for wd in widths)
    border = ''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>' for s in ('top', 'bottom'))
    xml = [para(caption, 'tablehead', '<w:keepNext/>'),
           f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}pt" w:type="dxa"/><w:jc w:val="center"/>'
           f'<w:tblBorders>{border}<w:insideH w:val="single" w:sz="2" w:space="0" w:color="auto"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:start w:w="2.5pt" w:type="dxa"/><w:end w:w="2.5pt" w:type="dxa"/></w:tblCellMar>'
           f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for r, row in enumerate(rows):
        head = r < header_rows
        tr = '<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if head else '') + '<w:jc w:val="center"/></w:trPr>'
        for c, cell in enumerate(row):
            style = 'tablecolhead' if head else 'tablecopy'
            align = '' if head else ('<w:jc w:val="start"/>' if c < left_cols else '<w:jc w:val="center"/>')
            tr += (f'<w:tc><w:tcPr><w:tcW w:w="{widths[c]}pt" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                   f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{"<w:keepNext/>" if r < len(rows) - 1 or note else ""}{align}</w:pPr>{runs(cell)}</w:p></w:tc>')
        xml.append(tr + '</w:tr>')
    xml.append('</w:tbl>')
    if note:
        xml.append(f'<w:p><w:pPr><w:pStyle w:val="tablecopy"/><w:spacing w:before="2pt" w:after="6pt"/></w:pPr>{runs(note, size=14)}</w:p>')
    else:
        xml.append('<w:p><w:pPr><w:spacing w:after="0pt"/><w:rPr><w:sz w:val="8"/></w:rPr></w:pPr></w:p>')
    return ''.join(xml)


def section(cols, first=False):
    """Section properties that END the current section."""
    pg = ('<w:pgSz w:w="612pt" w:h="792pt" w:code="1"/><w:pgMar w:top="54pt" w:right="44.65pt" w:bottom="72pt" '
          'w:left="44.65pt" w:header="36pt" w:footer="36pt" w:gutter="0pt"/>')
    c = f'<w:cols w:num="2" w:space="18pt"/>' if cols == 2 else '<w:cols w:space="36pt"/>'
    if first:
        return f'<w:sectPr><w:footerReference w:type="first" r:id="rId8"/>{pg}{c}<w:titlePg/><w:docGrid w:linePitch="360"/></w:sectPr>'
    return f'<w:sectPr><w:type w:val="continuous"/>{pg}{c}<w:docGrid w:linePitch="360"/></w:sectPr>'


def section_break(cols, first=False):
    return f'<w:p><w:pPr><w:spacing w:before="0pt" w:after="0pt" w:line="12pt" w:lineRule="auto"/>{section(cols, first)}</w:pPr></w:p>'


# ----------------------------------------------------------------------------- numbers
def pct(x, digits=1):
    return f'{100 * x:.{digits}f}'


def build_body():
    A = yaml.safe_load(open(RES / 'ablation/summary.yaml'))
    S = yaml.safe_load(open(RES / 'sensitivity/summary.yaml'))
    D = yaml.safe_load(open(RES / 'ablation/blackout_drift.yaml'))
    ng, g = A['arms']['no_gallery'], A['arms']['gallery']
    gb, nb = g['blackout'], ng['blackout']
    pair = A['blackout_paired']['gallery']
    gl, gall = g['natural_reassociation']['long'], g['natural_reassociation']['all']
    nall = ng['natural_reassociation']['all']
    dec = g['gallery_reconnections']
    import csv
    sims = {'correct': [], 'incorrect': []}
    for r in csv.DictReader(open(RES / 'ablation/gallery_decisions.csv')):
        if r['arm'] == 'gallery' and r['status'] in sims:
            sims[r['status']].append(float(r['similarity']))
    dec_s = {arm: v['gallery_reconnections'] for arm, v in S['arms'].items()}
    assert A['controlled_internal_tracks_identical'] and S['controlled_internal_tracks_identical']

    x = []
    # ---------------- title / authors
    x.append(para('Does a Lost-Object Gallery Help? A Controlled Ablation of Appearance-Based Identity Recovery in Segmentation-Driven Vehicle Tracking', 'papertitle'))
    x.append(section_break(1, first=True))
    for i, name in enumerate(['Caden Graf', 'Jordan Brown']):
        lead = '<w:r><w:br w:type="column"/></w:r>' if i == 1 else ''
        x.append(f'<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="5pt" w:after="0pt"/></w:pPr>{lead}{runs(name, 22)}</w:p>')
        x.append(f'<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0pt" w:after="0pt"/></w:pPr>{runs("*Department of Computer Science*", 18)}</w:p>')
        x.append(f'<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0pt" w:after="0pt"/></w:pPr>{runs("*University of North Dakota*", 18)}</w:p>')
        last = i == 1
        brk = ''
        x.append(f'<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="0pt" w:after="12pt"/>'
                 + (section(2) if last else '') + f'</w:pPr>{runs("Grand Forks, ND, USA", 18)}{brk}</w:p>')

    # ---------------- abstract
    x.append('<w:p><w:pPr><w:pStyle w:val="Abstract"/></w:pPr><w:r><w:rPr><w:i/><w:iCs/></w:rPr><w:t>Abstract</w:t></w:r><w:r><w:t>—</w:t></w:r>'
             + runs(f'Online trackers typically assign a new identity to any object that stays undetected longer than their local track buffer. A lost-object gallery stores the appearance embedding of deleted tracks so that a returning object can reclaim its original identity. We built a tracking pipeline from a pretrained Co-DINO/RefineMask instance-segmentation network with a learned 256-dimensional re-identification (ReID) branch and the McByte++ tracker, and ran a controlled comparison with and without its gallery on the KITTI MOTS validation set. The two arms receive bit-identical masks and embeddings, and we verified that their internal tracks are byte-identical, so every difference comes from the gallery. In 72 controlled 25-frame disappearances, the gallery raises the correct ID recovery rate from {pct(nb["recovery_rate"])}% to {pct(gb["recovery_rate"])}% (exact McNemar *p* = {pair["mcnemar_p"]:.1e}). On natural video, however, {pct(gl["incorrect_rate"])}% of its long-gap reassociations are incorrect, and HOTA falls from {ng["trackeval"]["HOTA"]:.2f} to {g["trackeval"]["HOTA"]:.2f}. A post-hoc threshold sweep shows a clear recovery–error tradeoff. Among published methods on the same split, the pipeline’s sMOTSA exceeds TrackR-CNN, and with the gallery it makes fewer ID switches than all but one. Diagnostics link most missed recoveries to appearance drift that coincides with large changes in object scale.')
             + '</w:p>')
    x.append('<w:p><w:pPr><w:pStyle w:val="Keywords"/></w:pPr><w:r><w:rPr><w:i/><w:iCs/></w:rPr><w:t>Keywords</w:t></w:r><w:r><w:t>—</w:t></w:r>'
             + runs('multi-object tracking and segmentation, re-identification, lost-object gallery, ablation study, KITTI MOTS') + '</w:p>')

    # ---------------- I. Introduction
    x.append(H1('Introduction'))
    x.append(P('Multi-object tracking and segmentation (MOTS) {mots} must output a pixel mask and a persistent identity (ID) for every object in every frame. Identity is the fragile part. When a car is occluded, missed by the detector, or leaves the field of view, a tracker keeps its track only for a short buffer; after that the track is deleted, and if the car returns it receives a new ID. Accurate masks alone do not prevent such identity fragmentation {mots}.'))
    x.append(P('A common remedy is to keep appearance evidence for objects that are no longer tracked. Deep appearance descriptors {deepsort} and re-identification of recently lost tracks {tracktor} are widely used for this purpose. McByte++ {mcbyte} makes the idea explicit with a *lost-object gallery*: every deleted track deposits its mean appearance embedding in a memory bank, and a newly born track that matches a stored embedding inherits the old ID. A gallery can only help if returning objects still resemble their stored embeddings, and it can also hurt by attaching a departed object’s ID to a different object that looks similar. Whether the net effect is positive is an empirical question that depends on the appearance model and the domain.'))
    x.append(P('This work answers that question with a controlled ablation. Our contributions are:'))
    x.append(bullets([
        'A working pipeline that couples a pretrained instance-segmentation network with a learned appearance branch {codetr,refinemask} to an online tracker with a lost-object gallery {mcbyte}.',
        'A controlled comparison with and without the gallery on the same labeled video dataset (the nine KITTI MOTS {kitti,mots} validation sequences), with verified identical inputs and internal tracks, plus a GT-selected *blackout* protocol that produces enough long-gap return events for a paired test.',
        'Two identity metrics, the **correct ID recovery rate** and the **incorrect reassociation rate**, reported with 95% confidence intervals, a threshold-sensitivity analysis, failure diagnostics, representative success and failure cases, and a comparison with published KITTI MOTS results.',
    ]))
    x.append(H2('Scope and Response to Midterm Feedback'))
    x.append(P('The midterm proposal targeted a broader system: periodic RF-DETR Seg discovery {rfdetr}, learned temporal mask propagation, knowledge distillation into a compact student, relative geometry, and optional edge deployment. The midterm feedback narrowed the required scope to (i) a basic tracking pipeline using a pretrained segmentation model and learned appearance features, (ii) a controlled comparison with and without the lost-object gallery on one labeled video dataset, and (iii) the correct ID recovery rate, the incorrect reassociation rate, and representative success and failure cases. It stated that distillation, geometry, and edge deployment are optional. We followed this scope exactly. Section III addresses (i), Sections III-C, IV-B, and V address (ii), and Sections V and VI address (iii). We did not pursue the optional items.'))
    x.append(P('Two choices differ from the proposal. First, we use KITTI MOTS rather than DAVIS, MOSE, or UAVDT, because it provides instance masks *and* persistent vehicle identities on the same video, which both required metrics need. Second, we use Co-DINO/RefineMask rather than RF-DETR Seg as the segmentation front end. In an earlier comparison on the same KITTI MOTS validation set, which held a separate frozen TransReID appearance model and a simple local tracker fixed, the pretrained RF-DETR Seg front end reached HOTA 70.23 versus 77.98 for a Co-DINO/RefineMask front end. It was faster end to end (36.8 vs. 127.5 ms/frame on 200 frames, RTX 4090) but less accurate. Detection quality bounds identity quality, so we kept the more accurate model.'))

    # ---------------- II. Related work
    x.append(H1('Related Work'))
    x.append(P('*Tracking-by-detection.* SORT {sort} associates detections with Kalman-filter {kalman} predictions by Hungarian matching {hungarian}. ByteTrack {bytetrack} also associates low-confidence detections, which reduces fragmentation. Camera-motion compensation and appearance fusion, as in BoT-SORT {botsort} and StrongSORT {strongsort}, improve robustness on moving platforms. All of these keep a lost track only for a fixed buffer.'))
    x.append(P('*Appearance and re-identification.* DeepSORT {deepsort} added a learned appearance descriptor and a per-track feature gallery for matching within the buffer. Tracktor {tracktor} re-identifies recently killed tracks with a Siamese network. FairMOT {fairmot} learns detection and ReID features jointly. Metric-learning losses such as the batch-hard triplet loss {triplet} are standard for training ReID embeddings, and VRAI {vrai} provides vehicle identities from aerial views. McByte++ {mcbyte} adds mask cues and a long-term identity bank that can reconnect an ID after its track was deleted; this bank is the lost-object gallery we ablate.'))
    x.append(P('*Segmentation and memory.* Co-DETR {codetr} with a ViT-L backbone {vit} and the RefineMask head {refinemask} gives strong COCO {coco} instance masks. Video object segmentation models with streaming memory, such as SAM 2 {sam2}, Cutie {cutie}, and EdgeTAM {edgetam}, propagate masks over time but do not decide whether a reappearing object is new or returning.'))
    x.append(P('*Evaluation.* MOTS {mots} extends CLEAR MOT {clear} to masks (sMOTSA). IDF1 {idf1} measures identity consistency, and HOTA {hota} balances detection and association. None of these isolates *recovery after absence*: a tracker that never reconnects and one that reconnects wrongly can obtain similar scores. Our metrics in Section IV-C separate the two effects.'))

    # ---------------- III. Methodology
    x.append(H1('Methodology'))
    x.append(figure(FIG / 'paper_pipeline.png', 'Pipeline. Masks and embeddings come from one shared network. The orange components form the lost-object gallery, which is the only part switched between the two experimental arms.'))
    x.append(H2('Segmentation and Appearance Model'))
    x.append(P('One shared network produces boxes, masks, and embeddings (Fig. 1). The Co-DINO detector {codetr} with a ViT-L backbone {vit} and the RefineMask instance head {refinemask} are initialized from the authors’ COCO-pretrained {coco} checkpoint. We added a ReID branch: mask-guided pooling of region features followed by a projection to a 256-dimensional L2-normalized embedding. The model was fine-tuned for 12 epochs on the 12 KITTI MOTS training sequences (detection, mask, and sequence-local identity losses) and on VRAI {vrai} vehicle identities (identity classification and batch-hard triplet loss {triplet}, margin 0.3). The backbone was frozen for two epochs and its last four blocks were then unfrozen. With its own simple tracker, this model reaches HOTA 79.44 and sMOTSA 77.35 on KITTI MOTS validation cars, confirming a competent front end. For this study the network is **frozen**: it is run once per frame and its outputs are cached.'))
    x.append(H2('Tracker and Lost-Object Gallery'))
    x.append(P('Association uses the published McByte++ implementation {mcbyte} at a pinned revision, with Kalman prediction {kalman}, ByteTrack-style two-stage matching {bytetrack}, and sparse optical-flow camera-motion compensation. Its OSNet person-ReID network is replaced by a lookup of our cached vehicle embedding for the matched detection; the lookup requires box IoU ≥ 0.95, so a track never borrows another detection’s appearance. Mask propagation is disabled so that only the gallery differs between the arms.'))
    x.append(P('A track that stays unmatched longer than the 15-frame buffer is deleted. If it holds at least one embedding, its mean embedding is stored in the gallery under its exported ID. While a new track is at most 10 frames old, McByte++ compares its mean embedding with every stored identity that is not currently in use. It accepts a match only if the pair are mutual nearest neighbors with cosine similarity ≥ τ (default τ = 0.70). The new track then inherits the stored ID and the entry is removed. Gallery entries never expire.'))
    x.append(H2('Controlled Ablation Design'))
    x.append(P('The two arms, *no gallery* and *gallery*, differ in exactly one configuration flag (reid_reconnect_enabled). Both replay the identical cached masks, boxes, scores, and embeddings, and use identical tracker settings. Reading the McByte++ code shows that the gallery only rewrites the exported label of a track; association, Kalman state, and track lifetimes never read that label. We verified this empirically: the internal track files of the two arms are byte-identical on all nine validation sequences. One implementation detail had to be fixed to obtain this property. McByte++ allocates IDs from a process-global counter, which we reset at the start of every replay; otherwise parallel workers number tracks differently.'))

    # ---------------- IV. Data and experimental setup
    x.append(H1('Data and Experimental Setup'))
    x.append(H2('Dataset'))
    x.append(P('We use the conventional KITTI MOTS {kitti,mots} validation split: sequences 0002, 0006, 0007, 0008, 0010, 0013, 0014, 0016, and 0018, totaling 2,981 frames at 10 frames per second with dense car instance masks and identities. These sequences were excluded from training and checkpoint selection, which used held-out VRAI calibration identities. The front-end choice in Section I-A was, however, made on validation results. Evaluation covers the car class.'))
    x.append(H2('Scenarios'))
    x.append(P(f'*Natural.* The full validation videos, in which cars disappear through occlusion, detector misses, or leaving the view. Long natural returns are rare in KITTI because the ego vehicle usually drives past cars for good: only {g["natural_returns"]["long"]["events"]} return events have a gap of at least 16 frames.'))
    x.append(P(f'*Controlled blackout.* To obtain enough long-gap events, we withhold one target car’s detections for 25 frames (2.5 s), which exceeds the 15-frame buffer and forces track deletion. Images and all other cars are untouched. A detection is withheld if its mask IoU with the target’s ground-truth (GT) mask is ≥ 0.3, or if at least 50% of its mask lies on the target. Targets are selected **from GT annotation coverage only**, before any tracking output was inspected: the window starts at the car’s 15th annotated frame, and at least 10 annotated frames must follow within 30 frames after the window. A long track may contribute further windows, each after a fresh 15-frame re-enrollment. The rule was revised once, before any blackout outcome was evaluated, because its first version yielded only 28 targets. Each target is replayed separately from frame 0, which gives {gb["targets"]} targets from eight of the nine sequences (no car in 0013 qualifies), paired across the two arms.'))
    x.append(H2('Metrics'))
    x.append(P('Predicted and GT masks are matched one-to-one in every frame by Hungarian assignment {hungarian} at mask IoU ≥ 0.5.'))
    x.append(P('*Correct ID recovery rate.* A *return event* occurs when a GT car is matched, then unmatched for at least 2 frames, then matched again. The expected ID is the one the car carried just before the gap. At the first matched frame after the gap, the outcome is *correct* (same ID), *wrong ID* (an ID previously worn by a different car), or *new ID* (fragmentation). The rate is correct events divided by all events. Gaps of at least 16 frames, which the local buffer cannot bridge, are reported separately as *long*.'))
    x.append(P('*Incorrect reassociation rate.* A *reassociation claim* occurs when a predicted ID is absent from the output for at least 2 frames and then reappears. The claim is incorrect if the GT car under that ID before the gap differs from the GT car after it. Claims with no GT car on either side are reported as unscored. The rate is incorrect claims divided by scored claims. This ID-centric view captures an error that return events miss: a newly appearing car inheriting a departed car’s ID.'))
    x.append(P('We also log every gallery decision (similarity, runner-up similarity, bank size) and score it against GT. HOTA, AssA, IDF1, ID switches (IDSW), and sMOTSA come from the official TrackEval {trackeval} implementation {hota,idf1,clear}. Rates carry Wilson 95% confidence intervals {wilson}, and the paired blackout outcomes are compared with an exact McNemar test {mcnemar}.'))
    x.append(H2('Implementation and Reproducibility'))
    x.append(P('Replays run on CPU with eight parallel workers; all 162 primary replays finish in under two minutes (an RTX 4090 GPU was used only for the one-time network pass). Replays are deterministic, and the gallery arm reproduces our earlier McByte++ benchmark exactly (HOTA 79.55, IDF1 88.79, 19 IDSW). The threshold τ = 0.70 is the upstream default and was fixed before any result was observed. One command per stage regenerates all tables and figures; the submitted code and its README list the steps.'))

    # ---------------- V. Results
    x.append(H1('Results'))
    x.append(H2('Controlled Comparison'))
    ci = lambda r: f'{pct(r["recovery_rate"])} [{pct(r["recovery_ci_low"])}, {pct(r["recovery_ci_high"])}]'
    cc = lambda c: f'{pct(c["incorrect_rate"])} [{pct(c["incorrect_ci_low"])}, {pct(c["incorrect_ci_high"])}]' if c['scored'] else 'n/a (0 claims)'
    rows = [['Metric', 'No gallery', 'Gallery (τ = 0.70)'],
            ['*Identity recovery (%) [95% CI]*', '', ''],
            [f'Controlled blackout (n = {gb["events"]})', ci(nb), ci(gb)],
            [f'Natural, all gaps (n = {g["natural_returns"]["all"]["events"]})', ci(ng['natural_returns']['all']), ci(g['natural_returns']['all'])],
            [f'Natural, gaps ≥ 16 frames (n = {g["natural_returns"]["long"]["events"]})', ci(ng['natural_returns']['long']), ci(g['natural_returns']['long'])],
            ['*Incorrect reassociation (%) [95% CI]*', '', ''],
            [f'Natural, all gaps', cc(nall) + f' ({nall["incorrect"]}/{nall["scored"]})', cc(gall) + f' ({gall["incorrect"]}/{gall["scored"]})'],
            ['Natural, gaps ≥ 16 frames', cc(ng['natural_reassociation']['long']), cc(gl) + f' ({gl["incorrect"]}/{gl["scored"]})'],
            ['*Standard MOTS metrics*', '', ''],
            ['HOTA / AssA (%)', f'{ng["trackeval"]["HOTA"]:.2f} / {ng["trackeval"]["AssA"]:.2f}', f'{g["trackeval"]["HOTA"]:.2f} / {g["trackeval"]["AssA"]:.2f}'],
            ['IDF1 (%) / IDSW (count)', f'{ng["trackeval"]["IDF1"]:.2f} / {int(ng["trackeval"]["IDSW"])}', f'{g["trackeval"]["IDF1"]:.2f} / {int(g["trackeval"]["IDSW"])}'],
            ['sMOTSA (%)', f'{ng["trackeval"]["sMOTSA"]:.2f}', f'{g["trackeval"]["sMOTSA"]:.2f}']]
    x.append(table('Controlled comparison on KITTI MOTS validation (car)', rows, [100, 76, 76],
                   note='n = number of return events. Rates are percentages; brackets give Wilson 95% CIs. Both arms use identical masks, embeddings, and internal tracks.'))
    x.append(P(f'Table I summarizes the comparison. Without the gallery, no controlled target recovers its ID: once the 15-frame buffer expires, the old track is deleted, and the car returns under a new ID or under another car’s ID. With the gallery, {gb["correct"]} of {gb["events"]} scored targets recover ({pct(gb["recovery_rate"])}%). The paired comparison is one-sided: {pair["recovered_only_with"]} targets recover only with the gallery and {pair["recovered_only_without"]} only without it (exact McNemar *p* = {pair["mcnemar_p"]:.1e}). Wrong-ID outcomes are similar ({nb["wrong_id"]} vs. {gb["wrong_id"]}). {gb["unenrolled"]} targets were never tracked before their window and {gb["not_reacquired"]} was never re-detected; these are identical in both arms and excluded from the rates. On natural video, the recovery rate over all {g["natural_returns"]["all"]["events"]} return events rises from {pct(ng["natural_returns"]["all"]["recovery_rate"])}% to {pct(g["natural_returns"]["all"]["recovery_rate"])}%, but the intervals overlap.'))
    x.append(P(f'The cost appears in the reassociation metric. The gallery makes {gl["scored"]} scored long-gap reassociations on natural video, and {gl["incorrect"]} of them ({pct(gl["incorrect_rate"])}%) attach the ID to the wrong car. The decision log agrees: of {dec["correct"] + dec["incorrect"]} scored gallery reconnections, {dec["incorrect"]} are wrong. These errors cost more association quality than the recoveries gain: HOTA drops by {ng["trackeval"]["HOTA"] - g["trackeval"]["HOTA"]:.2f} points and IDF1 by {ng["trackeval"]["IDF1"] - g["trackeval"]["IDF1"]:.2f}, although IDSW falls from {int(ng["trackeval"]["IDSW"])} to {int(g["trackeval"]["IDSW"])}. Fig. 2 shows that most incorrect reconnections were accepted with similarity just above τ ({sum(v < 0.75 for v in sims["incorrect"])} of {len(sims["incorrect"])} below 0.75), whereas correct ones span {min(sims["correct"]):.2f} to {max(sims["correct"]):.2f}.'))
    x.append(figure(FIG / 'paper_similarity.png', 'Cosine similarity of every scored gallery reconnection on natural validation video (τ = 0.70). Most incorrect matches lie just above the threshold.'))
    x.append(H2('Comparison with Published Methods'))
    te = {k: trackeval(f'{f}/car_summary.txt') for k, f in [
        ('no', 'ablation/trackeval/no_gallery'), ('g70', 'ablation/trackeval/gallery'),
        ('g90', 'sensitivity/trackeval/gallery_t090')]}
    import csv as _csv
    teacher = next(_csv.DictReader(open(RES / 'teacher/kitti_mots_summary.csv')))
    prow = [['Method', 'Front end', 'sMOTSA', 'MOTSA', 'IDS']]
    prow += [[f'{m} {{{k}}}', d, a, b, c] for m, k, d, a, b, c in PUBLISHED]
    prow += [['**Ours**, simple tracker', 'Co-DINO', f'{float(teacher["sMOTSA"]):.1f}', f'{float(teacher["MOTSA"]):.1f}', teacher['IDSW']],
             ['**Ours**, no gallery', 'Co-DINO', f'{te["no"]["sMOTA"]:.1f}', f'{te["no"]["MOTA"]:.1f}', f'{int(te["no"]["IDSW"])}'],
             ['**Ours**, gallery τ = 0.70', 'Co-DINO', f'{te["g70"]["sMOTA"]:.1f}', f'{te["g70"]["MOTA"]:.1f}', f'{int(te["g70"]["IDSW"])}'],
             ['**Ours**, gallery τ = 0.90', 'Co-DINO', f'{te["g90"]["sMOTA"]:.1f}', f'{te["g90"]["MOTA"]:.1f}', f'{int(te["g90"]["IDSW"])}']]
    x.append(table('Published results on KITTI MOTS validation (car)', prow, [98, 66, 34, 34, 20],
                   note='sMOTSA and MOTSA in %; IDS = ID switches. Published values are copied from each paper’s own validation table; ours are computed with TrackEval. Ours use Co-DINO/RefineMask with McByte++ except the simple-tracker row. Training data and detectors differ (e.g., TrackR-CNN pre-trains on COCO and Mapillary; ours uses COCO, KITTI MOTS, and VRAI), so this table gives context, not a controlled comparison.'))
    x.append(P(f'Table II places the complete pipeline among published methods evaluated on the same validation split. Its sMOTSA ({te["g70"]["sMOTA"]:.1f}) is above TrackR-CNN {{mots}} and close to MOTS R-CNN {{motsrcnn}}, but below MOTSFusion {{motsfusion}}, which adds depth and 3D reconstruction, and the PointTrack family {{pointtrack,pointtrackpp}}. Its MOTSA ({te["g70"]["MOTA"]:.1f}) is the lowest in the table: the front end misses more cars ({int(te["g70"]["CLR_FN"])} false negatives), although its masks are tighter (MOTSP {te["g70"]["MOTP"]:.1f} versus 87.2 for TrackR-CNN {{mots}}). Association is the strong part: McByte++ with our embeddings makes {int(te["g70"]["IDSW"])} ID switches with the gallery, fewer than every listed method except PointTrack++, and {int(te["no"]["IDSW"])} without it, roughly half the {teacher["IDSW"]} of our own simple tracker. The gallery itself changes sMOTSA by less than 0.1 point, so its effect is invisible at this level; Table I is needed to measure it.'))
    x.append(H2('Threshold Sensitivity (Post Hoc)'))
    srows = [['Arm', 'HOTA (%)', 'IDF1 (%)', 'Blackout recovery (%)', 'Long-gap incorrect reassoc. (%)', 'McNemar *p* (vs. none)']]
    for arm, v in S['arms'].items():
        lab = 'No gallery' if arm == 'no_gallery' else f'τ = {int(arm[-3:]) / 100:.2f}'
        c = v['natural_reassociation']['long']
        p = S['blackout_paired'].get(arm, {}).get('mcnemar_p')
        srows.append([lab, f'{v["trackeval"]["HOTA"]:.2f}', f'{v["trackeval"]["IDF1"]:.2f}',
                      f'{pct(v["blackout"]["recovery_rate"])} ({v["blackout"]["correct"]}/{v["blackout"]["events"]})',
                      f'{pct(c["incorrect_rate"])} ({c["incorrect"]}/{c["scored"]})' if c['scored'] else 'n/a',
                      f'{p:.1e}' if p is not None else '—'])
    x.append(table('Gallery acceptance threshold sensitivity', srows, [40, 31, 31, 52, 56, 42],
                   note='Thresholds 0.80 and 0.90 were added after the primary result was seen and use the same validation videos; they describe a tradeoff, not a tuned operating point.'))
    t9 = S['arms']['gallery_t090']
    x.append(P(f'Table III and Fig. 3 show that raising τ removes false reconnections faster than true ones: on natural video, incorrect gallery decisions fall from {dec_s["gallery_t070"]["incorrect"]} to {dec_s["gallery_t080"]["incorrect"]} to {dec_s["gallery_t090"]["incorrect"]}, while correct ones fall from {dec_s["gallery_t070"]["correct"]} to {dec_s["gallery_t080"]["correct"]} to {dec_s["gallery_t090"]["correct"]}. At τ = 0.90 the gallery makes no incorrect long-gap reassociations and improves HOTA to {t9["trackeval"]["HOTA"]:.2f} and IDF1 to {t9["trackeval"]["IDF1"]:.2f}, above the no-gallery arm. However, it recovers only {pct(t9["blackout"]["recovery_rate"])}% of controlled disappearances. Every threshold still recovers significantly more blackout targets than no gallery and never loses a recovery that the baseline made. The no-gallery and τ = 0.70 rows reproduce Table I exactly.'))
    x.append(figure(FIG / 'paper_tradeoff.png', 'Recovery–error tradeoff of the acceptance threshold τ. (a) Correct ID recovery rate under controlled 25-frame blackouts. (b) Incorrect reassociation rate for natural gaps of at least 16 frames. Labels give rate and count.'))
    x.append(section_break(2))
    x.append(figure(FIG / 'paper_cases.jpg', 'Representative blackout cases (KITTI MOTS validation). Columns: last frame before the 25-frame blackout, and 5 frames after return without and with the gallery. The yellow outline marks the GT target; colors encode predicted IDs. Rows: success, wrong-ID failure, missed recovery.', width=FULL_W))
    x.append(section_break(1))
    x.append(H2('Failure Diagnostics'))
    drows = [['Gallery outcome', 'n', 'Median self-similarity', 'Below τ = 0.70', 'Median area ratio']]
    for k, lab in [('correct', 'Correct'), ('new_id', 'New ID (missed)'), ('wrong_id', 'Wrong ID')]:
        d = D[k]
        drows.append([lab, str(d['n']), f'{d["median_self_similarity"]:.2f}', f'{d["below_threshold"]}/{d["n"]}', f'{d["median_area_ratio"]:.2f}×'])
    x.append(table('Appearance drift of blackout targets by gallery outcome', drows, [60, 20, 60, 50, 60],
                   note='Self-similarity: cosine between the mean embedding of the target’s own detections in the 10 frames before and after the blackout. Area ratio: mean GT mask area after / before.'))
    x.append(P(f'To separate appearance failure from gallery-logic failure, Table IV compares each blackout target’s embeddings before and after the gap, using GT-matched detections. Successful recoveries keep their appearance (median self-similarity {D["correct"]["median_self_similarity"]:.2f}) and their scale (area ratio {D["correct"]["median_area_ratio"]:.2f}×). Missed recoveries have a median self-similarity of {D["new_id"]["median_self_similarity"]:.2f}, and {D["new_id"]["below_threshold"]} of {D["new_id"]["n"]} fall below τ. Their median area grew {D["new_id"]["median_area_ratio"]:.1f}× during the 2.5 s gap as they came closer to the camera. Most misses therefore coincide with embedding drift rather than a failure of the gallery mechanism. The other {D["new_id"]["n"] - D["new_id"]["below_threshold"]} misses kept self-similarity above τ. In one of them another track had already taken the stored ID, in three the gallery made a different reconnection during the return window, and in six no reconnection was logged. Possible reasons include McByte++’s 10-frame reconnection window, mutual-nearest-neighbor exclusivity, and feature-update gates, and the fact that the gallery compares sparser track means than this diagnostic; we did not trace each case.'))
    x.append(H2('Representative Cases'))
    x.append(P('Fig. 4 shows one success, one wrong-ID failure, and one missed recovery from the blackout scenario. In the success case (top row), a distant car at an intersection keeps a similar scale; without the gallery its ID changes from 17 to 22, and the gallery restores 17. In the wrong-ID case (middle row), a distant car grows 12.8× during the blackout (self-similarity 0.25) and the gallery assigns ID 4, which belonged to a car seen much earlier. In the missed case (bottom row), the car grows 5× (self-similarity 0.49) and receives a new ID in both arms. Ten further rendered cases are included with the submitted results.'))

    # ---------------- VI. Discussion & conclusion
    x.append(H1('Discussion and Conclusion'))
    x.append(P(f'*Why the gallery helps.* Recovery after the buffer expires is impossible without long-term memory, and the gallery turns this guaranteed ID loss into partial recovery whenever the returning object still looks like its stored embedding. In our successful recoveries the target’s scale barely changed (median area ratio {D["correct"]["median_area_ratio"]:.2f}×).'))
    x.append(P('*Why it hurts at the default threshold.* Two properties of driving video make an unbounded, never-expiring gallery risky. Most cars that leave the view never return, so the bank fills with departed identities. Many cars also share model and color. A newly appearing car that resembles any departed one inherits that ID. Return-event metrics barely register this error, because the new car has no earlier identity; the ID-centric reassociation rate and HOTA/IDF1 do. Reporting both views was therefore essential.'))
    x.append(P('*Implications.* The bottleneck is the appearance representation under scale and viewpoint change, not the gallery logic. Promising directions are scale-robust embedding training, margin- or ratio-based acceptance instead of an absolute threshold, gallery entries that expire with time or motion evidence, and threshold selection on training sequences.'))
    x.append(P('*Limitations.* Results come from one dataset and one object class. Natural long-gap returns are few (5 events), so natural long-gap rates have wide intervals and the controlled blackouts carry most of the statistical weight. The blackouts are synthetic detection outages rather than true occlusions. The sensitivity thresholds were examined post hoc on the evaluation data. McByte++ counts each stored feature twice toward its minimum-update rule, which we left unchanged because it affects both arms equally. Runtime and edge deployment were outside the required scope.'))
    x.append(P(f'*Conclusion.* In a verified controlled comparison, the lost-object gallery significantly increases correct ID recovery after long disappearances ({pct(nb["recovery_rate"])}% to {pct(gb["recovery_rate"])}%). At its default threshold, however, it causes frequent incorrect reassociations ({pct(gl["incorrect_rate"])}% of long-gap claims) that lower HOTA and IDF1. A conservative threshold yields a net gain at the cost of recall. With the current appearance features, the gallery is useful only if its acceptance rule favors precision.'))

    # ---------------- Acknowledgment / references
    x.append(H5('Acknowledgment'))
    x.append(P('We thank the course instructor for midterm feedback that focused the project scope. This report used Claude (Anthropic), an AI assistant, to help implement the ablation, evaluation, and figure scripts, run the experiments, and draft and format the text. All numbers in the tables and figures are produced by the released scripts from the logged outputs. The authors reviewed the methods, results, and text and take responsibility for them. We also thank the authors of KITTI MOTS, Co-DETR, RefineMask, McByte++, and TrackEval for releasing their data and code.'))
    x.append(H5('References'))
    refs_at = len(x)
    x.append('@@REFS@@')

    refs = ''.join(para(REFS[k], 'references') for k in ORDER)
    x[refs_at] = refs
    return ''.join(x)


def build(template, out=OUT, pdf=True):
    work = Path(tempfile.mkdtemp())
    with zipfile.ZipFile(template) as z:
        z.extractall(work)
    doc = (work / 'word/document.xml').read_text(encoding='utf-8')
    head = doc[:doc.index('<w:body>') + len('<w:body>')]
    final = section(2).replace('<w:type w:val="continuous"/>', '<w:type w:val="continuous"/>')
    body = build_body()
    (work / 'word/document.xml').write_text(head + body + final + '</w:body></w:document>', encoding='utf-8')
    # media + relationships
    media = work / 'word/media'
    media.mkdir(exist_ok=True)
    rels_path = work / 'word/_rels/document.xml.rels'
    rels = rels_path.read_text(encoding='utf-8')
    rels = re.sub(r'<Relationship Id="rId(9|10)"[^>]*/>', '', rels)  # template's example hyperlinks
    add = ''
    for rid, name, src in MEDIA:
        shutil.copy(src, media / name)
        add += f'<Relationship Id="{rid}" Type="http://purl.oclc.org/ooxml/officeDocument/relationships/image" Target="media/{name}"/>'
    rels_path.write_text(rels.replace('</Relationships>', add + '</Relationships>'), encoding='utf-8')
    ct_path = work / '[Content_Types].xml'
    ct = ct_path.read_text(encoding='utf-8')
    for ext, mime in [('png', 'image/png'), ('jpg', 'image/jpeg')]:
        if f'Extension="{ext}"' not in ct:
            ct = ct.replace('<Default Extension="xml"', f'<Default Extension="{ext}" ContentType="{mime}"/><Default Extension="xml"')
    ct_path.write_text(ct, encoding='utf-8')
    # first-page footer: drop the IEEE copyright placeholder
    footer = work / 'word/footer1.xml'
    footer.write_text(re.sub(r'<w:t([^>]*)>XXX[^<]*</w:t>', r'<w:t\1></w:t>', footer.read_text(encoding='utf-8')), encoding='utf-8')
    # document title metadata
    core = work / 'docProps/core.xml'
    if core.is_file():
        c = core.read_text(encoding='utf-8')
        c = re.sub(r'<dc:title>.*?</dc:title>', '<dc:title>Lost-Object Gallery Ablation</dc:title>', c)
        c = re.sub(r'<dc:creator>.*?</dc:creator>', '<dc:creator>Caden Graf; Jordan Brown</dc:creator>', c)
        core.write_text(c, encoding='utf-8')
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(work.rglob('*')):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    print(f'wrote {out}')
    if pdf:
        subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', str(out.parent), str(out)],
                       check=True, stdout=subprocess.DEVNULL)
        print(f'wrote {out.with_suffix(".pdf")}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True)
    parser.add_argument('--no-pdf', action='store_true')
    a = parser.parse_args()
    build(a.template, pdf=not a.no_pdf)
