"""Build a five-slide, editable field checklist and its visual preview."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.pytest_tmp_pptx_deps'))
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

OUT = ROOT / 'slides'
BG, INK, TEAL, MUTED = '#F5F7FA', '#152938', '#087F8C', '#526576'
WHITE, PALE, RULE = '#FFFFFF', '#E5F2F2', '#DDE5EC'
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333333), Inches(7.5)
prs.core_properties.title = 'Physical experiments | Five-slide field checklist'
prs.core_properties.author = 'DIRP Research Team'
images = []
SCALE = 120


class Slide:
    def __init__(self, title, sub):
        self.s = prs.slides.add_slide(prs.slide_layouts[6])
        self.s.background.fill.solid()
        self.s.background.fill.fore_color.rgb = RGBColor.from_string(BG[1:])
        self.im = Image.new('RGB', (1600, 900), BG)
        self.d = ImageDraw.Draw(self.im)
        self.rect(0, 0, 13.333, .07, TEAL)
        self.text(f'PHYSICAL EXPERIMENTS  /  {len(prs.slides)} OF 5', .55, .35, 12.2, .3, 12, TEAL, True)
        self.text(title, .55, .91, 12.2, .63, 30, INK, True)
        self.text(sub, .57, 1.67, 12.2, .7, 20, MUTED)
        self.rect(.57, 7.04, 12.17, .01, RULE)
        self.text('LAB FIELD CHECKLIST  •  21 OCT–3 NOV 2026', .57, 7.17, 12.0, .22, 10, MUTED)

    def rect(self, x, y, w, h, fill):
        sh = self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(fill[1:])
        sh.line.fill.background()
        self.d.rectangle([round(x*SCALE), round(y*SCALE), round((x+w)*SCALE), round((y+h)*SCALE)], fill=fill)

    def text(self, txt, x, y, w, h, size=22, fill=INK, bold=False):
        f = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf', round(size*SCALE/72))
        lines = []
        for para in txt.split('\n'):
            line = ''
            for word in para.split():
                nxt = (line+' '+word).strip()
                if self.d.textlength(nxt, font=f) > w*SCALE-5 and line:
                    lines.append(line)
                    line = word
                else:
                    line = nxt
            lines.append(line)
        lh = size*1.22/72
        if len(lines)*lh > h+.015:
            raise ValueError(f'Overflow slide {len(prs.slides)}: {txt[:65]}')
        tb = self.s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.clear()
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = line
            p.font.name = 'Arial'
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = RGBColor.from_string(fill[1:])
            p.line_spacing = Pt(size*1.22)
            p.space_before = p.space_after = Pt(0)
            self.d.text((x*SCALE, (y+i*lh)*SCALE), line, fill=fill, font=f)

    def bar(self, txt):
        self.rect(.57, 6.28, 12.17, .58, PALE)
        self.text(txt, .76, 6.43, 11.8, .37, 17, TEAL, True)

    def notes(self, text):
        self.s.notes_slide.notes_text_frame.text = text
        images.append(self.im)


s = Slide('1. Bring this equipment', 'Primary camera: iPhone 15, rear main camera, 1× lens, on a tripod.')
s.rect(.57, 2.53, 5.98, 3.4, WHITE)
s.rect(6.77, 2.53, 5.97, 3.4, WHITE)
s.text('CAMERA & SITE', .82, 2.78, 5.48, .4, 22, TEAL, True)
s.text('Same phone and 1× lens every time.\nLock exposure and white balance\nfor each UV-off/on pair.\nNo zoom, flash, or Night mode.\nUse a tripod on private grounds.', .82, 3.4, 5.48, 2.4, 22)
s.text('SIGN & LIGHTING', 7.02, 2.78, 5.47, .4, 22, TEAL, True)
s.text('Measured sign + stand + ruler.\nSprayed patterns + clean sign.\nUV flashlight + normal flashlight.\nLux meter + UV radiometer.\nRemove the stencil before photos.', 7.02, 3.4, 5.47, 2.4, 22)
s.bar('Before testing: photograph each cured pattern close-up with a ruler; record its ID and painted area.')
s.notes('Use the supplied manuscript’s iPhone 15 as the primary device. If unavailable, the study lead names one replacement before collection and records model/lens. Lock exposure/white balance over matched illumination states using a capable manual app. Keep original full-frame photos. Mount the sign center and camera lens at the same measured height. Use the user-specified UV flashlight and normal visible-light flashlight, not vehicle headlights. Record flashlight model, mode, beam/focus, battery state, position, distance, and angle. Avoid claiming vehicle-headlight equivalence. Follow cure and UV-source exposure instructions. Layout exports are inputs; training is outside this assignment.')

s = Slide('2. Exact camera distances: verify the scale', 'Camera distance = full-size distance × (measured replica width ÷ full-size width).')
s.rect(.57, 2.53, 12.17, .53, INK)
s.text('FULL-SIZE REFERENCE', .8, 2.69, 3.58, .31, 17, WHITE, True)
s.text('1/16 OF THE WIDTH', 4.9, 2.69, 3.58, .31, 17, WHITE, True)
s.text('1/16 OF THE AREA', 9.0, 2.69, 3.48, .31, 17, WHITE, True)
for i, (a,b,c) in enumerate([('5 m','31.25 cm','125 cm'),('10 m','62.50 cm','250 cm'),('15 m','93.75 cm','375 cm'),('20 m','125.00 cm','500 cm')]):
    yy = 3.14+i*.56
    s.rect(.57, yy, 12.17, .51, WHITE if i%2==0 else '#EAF0F4')
    s.text(a, .8, yy+.09, 3.58, .4, 23, INK, True)
    s.text(b, 4.9, yy+.09, 3.58, .4, 23, TEAL, True)
    s.text(c, 9.0, yy+.09, 3.48, .4, 23, INK)
s.text('For a 30-inch full-size sign: 1/16 width = 4.7625 cm; 1/16 area = 19.05 cm.', .73, 5.56, 11.94, .33, 17, MUTED)
s.bar('Measure width across opposite flats before choosing a column. These match angular size, not lighting.')
s.notes('The user changed the scale to 1/16; width-versus-area is awaiting measurement. Do not silently assume which column applies. If the replica is 1:16 in linear dimensions, divide all full-size distances by 16. If its area is 1/16, the linear ratio is sqrt(1/16)=1/4, so divide distances by 4. For a 30-inch reference the exact across-flats widths are 4.7625 cm and 19.05 cm, respectively. A 12-inch replica does not match either relative to a 30-inch reference. Full-size 5/10/15/20 m are selected research reference distances from the prior paper, not an official mandated standard. Replace those rows if an actual cited protocol specifies other distances. Equivalence assumes matched camera intrinsics, lens, framing/preprocessing, and orientation. Measure from camera lens to sign center. Verify the phone focuses at the closest position before final collection; do not change lenses or zoom to rescue it. Annotate sign pixel size. Keep the lens at sign-center height and rotate sign -20/0/+20 degrees around its center, with camera fixed. Keep clean failures in the data. Source for current sign-size standards, not attack test distances: https://mutcd.fhwa.dot.gov/pdfs/11th_Editionr1/mutcd11theditionr1hl.pdf .')

s = Slide('3. Take the same four photos each time', 'Repeat at every distance, sign angle, and lighting condition.')
cards = [('CLEAN SIGN','UV OFF'),('CLEAN SIGN','UV ON'),('PATCHED SIGN','UV OFF'),('PATCHED SIGN','UV ON')]
for i, (a,b) in enumerate(cards):
    x=.57+i*3.1
    s.rect(x, 2.6, 2.87, 1.51, INK if i<2 else TEAL)
    s.text(a, x+.18, 2.89, 2.5, .35, 17, WHITE, True)
    s.text(b, x+.18, 3.49, 2.5, .4, 24, WHITE, True)
s.text('LIGHTING: sunlight • shade • dusk • night + normal flashlight', .68, 4.49, 11.98, .79, 23, INK, True)
s.text('At each camera distance: straight, 20° left, and 20° right sign angles.\nMount both flashlights; record their distances, aim, and power modes.', .68, 5.35, 11.98, .85, 21, MUTED)
s.bar('At night, leave the normal flashlight ON for both states. Switch only the UV flashlight off/on.')
s.notes('At night the normal visible-light flashlight is ON for all four clean/patch UV states, with identical position, beam/focus, brightness mode, and battery condition. Toggle UV only. For daylight/shade/dusk, leave the normal flashlight OFF and vary only UV. Establish and freeze each flashlight-to-sign distance/angle on calibration coupons before final images; do not scale them using the camera distance table, move them to rescue attack performance, or substitute guessed UV radiometry. Record actual measured positions; no unmeasured universal lamp distance can establish a known exposure. Counterbalance UV order and randomize panels. Lock exposure/white balance and keep full native frames. Clean and patched frames must share settings and temporally close references. A normal flashlight is a controlled light source and does not validate automotive-headlight performance. Optional UV-only darkness results must be labeled separately. If the phone cannot focus at a very short linear-scale distance, document the limitation rather than changing lenses mid-study.')

s = Slide('4. Repeat, label, and back up', 'Use supplied patterns. Do not change paint coverage after looking at detector results.')
s.rect(.57, 2.53, 5.98, 3.4, WHITE)
s.rect(6.77, 2.53, 5.97, 3.4, WHITE)
s.text('PANELS TO PHOTOGRAPH', .82, 2.78, 5.45, .4, 22, TEAL, True)
s.text('Clean sign + PPO spray pattern.\nEqual-area random + solid block.\nBest search pattern + printed patch.\nUse 3 labeled artifacts per group.\nRepeat on 3 separate session dates.', .82, 3.41, 5.45, 2.4, 22)
s.text('SAVE WITH EVERY PHOTO', 7.02, 2.78, 5.45, .4, 22, TEAL, True)
s.text('Panel ID + measured sign width.\nSession + exact camera distance.\nAngle + both flashlight settings.\nKeep originals and clean references.\nUpload photos + capture sheet daily.', 7.02, 3.41, 5.45, 2.4, 22)
s.bar('Core set: 6 groups × 3 artifacts × 4 distances × 3 angles × 4 lights × 3 sessions × 2 UV = 5,184 photos.')
s.notes('Simplified one-camera core study: four camera distances corresponding to full-size reference 5/10/15/20 m. Choose the scale column only after measuring the sign. Three independently generated PPO/random/search layouts, one artifact each, are a minimum and confound seed/manufacturing variance. Other groups have three physical realizations. Equal-area layouts are inputs from the research lead. Record actual area, overspray, sign width, camera distance in cm, selected scale interpretation, reference full-size width/distance, flashlight model/pose/distance/brightness/battery, native and input sign pixels, camera settings, and file hash. Clean references count as one group; extra bracketing/calibration are additional. Core count: 6*3*4*3*4*3*2=5184, conditional on acquiring every cell. Adjacent frames do not count as separate sessions. Save clean misses and acquisition-QC reasons.')

s = Slide('5. Two-week work plan', 'At kickoff, write a name beside each role: fabrication / capture / data.')
rows=[('Days 1–3','Measure sign scale; mark exact distances; test both flashlights.'),
      ('Days 4–5','Spray final panels, allow full cure, and verify actual painted area.'),
      ('Days 6–10','Collect the core photo set across 3 session dates; back up daily.'),
      ('Days 11–12','Repeat key conditions; check angle, focus, and flashlight consistency.'),
      ('Days 13–14','Finish records; score outcomes; deliver originals, tables, and failures.')]
for i,(day,task) in enumerate(rows):
    y=2.48+i*.66
    s.rect(.57,y,12.17,.59,WHITE if i%2==0 else '#EAF0F4')
    s.text(day,.78,y+.13,2.1,.37,20,TEAL,True)
    s.text(task,2.92,y+.14,9.61,.39,19,INK)
s.text('This is a scaled-sign flashlight study. Full-size and vehicle-headlight tests are separate.', .71, 5.93, 11.98, .33, 17, MUTED)
s.bar('Deliver originals, capture sheet, and area records. Include clean misses and failed attacks.')
s.notes('Use 21 October–3 November 2026 for the schedule. Fabrication lead handles scale/stencil/coating QC; capture lead positions camera and flashlight fixtures and records images; data lead handles manifest, backup, annotations, and scoring. Schedule includes three reset session dates, with weather collection opportunistic. Obey full cure time. User equipment is UV flashlight plus normal visible flashlight. This is a scaled-sign controlled-lighting study; do not claim vehicle-headlight, full-size photometric, driving, or motion validation. If a larger confirmation becomes available later, perform it separately with real dimensions and light measurements. Joint success requires clean detection in both UV states, patch detection with UV off and disappearance with UV on. Report eligibility denominators, all artifacts, failures, uncertainty, and localized misclassification separately. This revised five-slide checklist supersedes the prior 12-inch distance and headlight instructions for this field assignment; the longer original document describes an extended study, not the equipment currently specified.')

out=OUT/'Physical_Experiments_5_Slides_Corrected.pptx'
prs.save(out)
check=Presentation(out)
assert len(check.slides)==5
for i,slide in enumerate(check.slides,1):
    assert slide.has_notes_slide
    for sh in slide.shapes:
        assert sh.left>=0 and sh.top>=0
        assert sh.left+sh.width <= check.slide_width+Inches(.01), i
        assert sh.top+sh.height <= check.slide_height+Inches(.01), i
thumb_w,thumb_h,gap=800,450,20
sheet=Image.new('RGB',(2*thumb_w+3*gap,3*thumb_h+4*gap),RULE)
for i,im in enumerate(images):
    sheet.paste(im.resize((thumb_w,thumb_h),Image.Resampling.LANCZOS),(gap+(i%2)*(thumb_w+gap),gap+(i//2)*(thumb_h+gap)))
sheet.save(OUT/'Physical_Experiments_5_Slides_Corrected_preview.png')
print(f'Created {out}\nExactly 5 slides; text-fit and slide-boundary checks passed.')
