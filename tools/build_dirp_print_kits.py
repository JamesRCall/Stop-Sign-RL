"""Generate one economical four-quadrant spray mask per saved DIRP model.

No detector inference or retraining is performed. Dependencies: numpy, Pillow,
shapely, trimesh, manifold3d (all in requirements.txt). Coordinates are mm.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Optional local development dependencies; peers should install the dedicated
# requirements.txt in their venv. These are not empirical artifacts.
local_deps = ROOT / '.local_deps' / 'printing'
if local_deps.is_dir():
    sys.path.insert(0, str(local_deps))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union
import trimesh
from shapely import set_precision
import manifold3d

MODEL_DIRS = {
    'yolo11': 'yolo11_N5_seed1000',
    'retinanet': 'retinanet_v2_N5_seed1000',
    'fasterrcnn': 'fasterrcnn_v2_N5_seed1000',
    'fcos': 'fcos_N5_seed1000',
    'rtdetr': 'rtdetr_N5_seed1000',
}
QUADRANTS = ('TL', 'TR', 'BL', 'BR')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def polygons(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry]
    return [p for g in geometry.geoms for p in polygons(g)]


def select_patterns(root):
    """Select recoverable trained cell traces, never infer a mask from its score.

    This explicit discovery mode is limited by which saved episodes include
    coordinates. The default CLI instead uses the frozen source snapshots.
    """
    result = {}
    for model, dirname in MODEL_DIRS.items():
        paths = [root/'runs/paper_data/eval'/f'{model}_summary.json',
                 root/'runs/paper_data/compare'/dirname/'ppo_summary.json']
        candidates, counts = [], []
        for source in paths:
            if not source.exists():
                continue
            obj = json.loads(source.read_text(encoding='utf-8'))
            rows = obj.get('episodes_detail', [])
            traced = 0
            for e in rows:
                trace = e.get('trace') or {}
                selected = trace.get('selected_indices')
                if not selected or not e.get('success'):
                    continue
                if not isinstance(selected, list) or len(selected) != len(set(selected)):
                    raise ValueError(f'Bad selected indices in {source}')
                if int(trace.get('grid_cell_px', 0)) != 16:
                    raise ValueError('Only the saved 16 px DIRP grid is supported')
                if float(e.get('after_conf', 1)) > .20:
                    continue
                traced += 1
                candidates.append((e, source, obj))
            counts.append({'file': str(source.relative_to(root)), 'episodes':len(rows),
                           'successful_recoverable_traces':traced})
        if not candidates:
            raise FileNotFoundError(f'No saved successful DIRP cell trace for {model}')
        e, source, obj = min(candidates, key=lambda t: (float(t[0]['area_frac']),
                     float(t[0]['after_conf']), int(t[0]['episode_index']), str(t[1])))
        fullpool = json.loads(paths[0].read_text(encoding='utf-8'))
        globalrows = [r for r in fullpool.get('episodes_detail',[]) if r.get('success')]
        best_summary = min(globalrows, key=lambda r:(r['area_frac'],r['after_conf'])) if globalrows else None
        result[model] = {
            'model':model, 'method':'DIRP / PPO',
            'selection_rule':'minimum saved successful area_frac with an explicit cell trace; tie: lower after_conf, episode_index, source path',
            'selection_is_global_optimum':False,
            'source_file':str(source.relative_to(root)), 'source_sha256':digest(source),
            'source_model_checkpoint':obj.get('model'), 'source_vecnormalize':obj.get('vecnorm'),
            'source_pools':counts, 'episode':e,
            'lowest_area_success_in_100_episode_summary': {
                k:best_summary.get(k) for k in ('episode_index','seed','area_frac','after_conf')
            } if best_summary else None,
            'warning':'Scene-conditioned digital success is not certification of this fixed physical layout. Some 100-episode summaries lack cell traces.'
        }
    return result


def alpha_geometry(sign, width):
    """Convert opaque image-pixel runs to millimeter polygons, with Y pointing up.

    Image rows grow downward; CAD coordinates grow upward. Keep this single
    conversion consistent for cell windows, quadrants, and assembly drawings.
    """
    a = np.asarray(sign.convert('RGBA'))[:,:,3] > 0
    h,w = a.shape
    pieces = []
    for r,row in enumerate(a):
        edges = np.flatnonzero(np.diff(np.r_[False,row,False].astype(np.int8)))
        for left,right in zip(edges[::2],edges[1::2]):
            pieces.append(box(left*width/w, (h-r-1)*width/h,
                              right*width/w, (h-r)*width/h))
    return unary_union(pieces), a


def patch_geometry(selected, alpha, a, width, cell=16):
    """Decode full-grid row-major cell IDs and clip windows to the sign alpha."""
    h,w = a.shape
    gw,gh = math.ceil(w/cell),math.ceil(h/cell)
    rects=[]
    for idx in selected:
        if isinstance(idx,bool) or int(idx)!=idx or not 0<=idx<gw*gh:
            raise ValueError(f'Invalid cell {idx}')
        row,col=divmod(int(idx),gw)
        x0,y0=col*cell,row*cell
        x1,y1=min(w,x0+cell),min(h,y0+cell)
        if np.mean(a[y0:y1,x0:x1]) < .60:
            raise ValueError(f'Saved cell {idx} is not valid on this sign asset')
        rects.append(box(x0*width/w,(h-y1)*width/h,x1*width/w,(h-y0)*width/h))
    return unary_union(rects).intersection(alpha)


def connect_cover(cover, region, bridge_width):
    """Join disconnected islands to the main cover; second pass restores strips."""
    count=0
    while len(polygons(cover))>1:
        parts=sorted(polygons(cover),key=lambda p:p.area,reverse=True)
        main=parts[0]
        island=min(parts[1:],key=lambda p:main.distance(p))
        p,q=nearest_points(main,island)
        bridge=LineString([p,q]).buffer(bridge_width/2,cap_style='square',join_style='mitre')
        updated=unary_union([cover,bridge.intersection(region)])
        if len(polygons(updated))>=len(parts):
            # Corner-only contact: add finite material around both endpoints.
            updated=unary_union([updated,p.buffer(bridge_width/2),q.buffer(bridge_width/2)]).intersection(region)
        if len(polygons(updated))>=len(parts):
            raise RuntimeError('Could not connect island without leaving quadrant')
        cover=updated
        count+=1
        if count>500:
            raise RuntimeError('Bridge construction did not converge')
    return cover,count


def reinforce_grid_nodes(cover, holes, region, width, bridge_width):
    # Diagonally touching cell windows otherwise create a non-manifold vertical
    # edge when STL vertices are welded by a slicer. Main-pass node webs become
    # small touch-up windows, preserving the two-pass final target.
    additions=[]
    for row in range(18):
        for col in range(18):
            pt=Point(min(col*16,265)*width/265, width-min(row*16,265)*width/265)
            if cover.distance(pt)<1e-6 and holes.distance(pt)<1e-6:
                additions.append(pt.buffer(bridge_width/2,quad_segs=8))
    return unary_union([cover]+additions).intersection(region) if additions else cover


def extrude(poly,height,z):
    poly=set_precision(poly,1e-5)
    contours=[np.asarray(poly.exterior.coords)[:-1]]+[np.asarray(r.coords)[:-1] for r in poly.interiors]
    raw=manifold3d.CrossSection(contours,manifold3d.FillRule.EvenOdd).extrude(height).to_mesh()
    mesh=trimesh.Trimesh(vertices=np.asarray(raw.vert_properties)[:,:3],faces=np.asarray(raw.tri_verts),process=False)
    if not mesh.is_volume:
        raise RuntimeError(f'Extrusion not closed: valid_poly={poly.is_valid}, area={poly.area}, watertight={mesh.is_watertight}, volume={mesh.volume}, euler={mesh.euler_number}')
    mesh.apply_translation([0,0,z])
    return mesh


def line_guides(width):
    """Blind etched centerlines and distance ticks, NOT guessed mounting holes."""
    x=width/2
    shapes=[box(x-.4,-7,x+.4,-1),box(x-.4,width+1,x+.4,width+7)]
    # Top/bottom centerline marks in solid material wherever it is present.
    shapes += [box(x-.25,10,x+.25,55),box(x-.25,width-55,x+.25,width-10)]
    for offset in range(10,56,5):
        half=2.5 if offset%10==0 else 1.5
        shapes.extend([box(x-half,offset-.2,x+half,offset+.2),
                       box(x-half,width-offset-.2,x+half,width-offset+.2)])
    return unary_union(shapes)


def registration_lips(width,clearance,wall,span=50):
    mid=width/2
    return unary_union([
        box(mid-span/2,-clearance-wall,mid+span/2,-clearance),
        box(mid-span/2,width+clearance,mid+span/2,width+clearance+wall),
        box(-clearance-wall,mid-span/2,-clearance,mid+span/2),
        box(width+clearance,mid-span/2,width+clearance+wall,mid+span/2),
    ])


def part_label(code,quad,width):
    glyphs={
        '1':['010','110','010','010','111'],
        '2':['111','001','111','100','111'],
        '3':['111','001','111','001','111'],
        '4':['101','101','111','001','001'],
        '5':['111','100','111','001','111'],
        'T':['111','010','010','010','010'],
        'L':['100','100','100','100','111'],
        'R':['110','101','110','101','101'],
        'B':['110','101','110','101','110'],
    }
    x=3 if quad.endswith('L') else width/2+3
    y=width+1.7 if quad.startswith('T') else -6.3
    pixels=[]
    for i,ch in enumerate(str(code)+quad):
        for row,line in enumerate(glyphs[ch]):
            for col,value in enumerate(line):
                if value=='1':
                    xx,yy=x+i*3.6+col*.9,y+(4-row)*.9
                    pixels.append(box(xx,yy,xx+.8,yy+.8))
    return unary_union(pixels)


def make_mesh(cover,region,args,quad,code):
    """Extrude one connected cover, add registration lips, and engrave blind marks.

    Installed +Z faces the spray. Printing requires laying that broad face on
    the bed, with lips up; reflecting XY would change the learned pattern.
    """
    # Paint-facing surface at +Z, registration walls toward the sign at low Z.
    top=args.lip_depth+args.thickness
    meshes=[extrude(cover,args.thickness,args.lip_depth)]
    lips=registration_lips(args.width,args.clearance,args.lip_wall).intersection(region)
    for p in polygons(lips):
        if p.area>1e-8:
            meshes.append(extrude(p,args.lip_depth+.15,0))
    mesh=trimesh.boolean.union(meshes,engine='manifold',check_volume=True) if len(meshes)>1 else meshes[0]
    # Blind ticks do not open the mask or change the paint pattern.
    guides=unary_union([line_guides(args.width),part_label(code,quad,args.width)]).intersection(region).intersection(cover)
    cuts=[extrude(p,.55,top-.35) for p in polygons(guides) if p.area>1e-7]
    if cuts:
        cutter=trimesh.boolean.union(cuts,engine='manifold',check_volume=True) if len(cuts)>1 else cuts[0]
        mesh=trimesh.boolean.difference([mesh,cutter],engine='manifold',check_volume=True)
    mesh.remove_unreferenced_vertices()
    if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume<=0:
        raise RuntimeError(f'Invalid mesh: {quad}')
    if len(mesh.split(only_watertight=False)) != 1:
        raise RuntimeError(f'Loose plastic island in {quad}')
    # Keep assembly offsets in manifest, move each part to a local positive origin.
    origin=mesh.bounds[0].copy()
    mesh.apply_translation(-origin)
    return mesh,origin.tolist()


def svg_file(path,geometry,width,apron,caption):
    def ring(coords):
        return 'M '+' L '.join(f'{x:.5f},{width-y:.5f}' for x,y in coords)+' Z'
    paths=[]
    for p in polygons(geometry):
        d=ring(p.exterior.coords)+' '+' '.join(ring(r.coords) for r in p.interiors)
        paths.append(f'<path d="{d}" fill="#526576" fill-rule="evenodd"/>')
    size=width+2*apron
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}mm" height="{size}mm" viewBox="{-apron} {-apron} {size} {size}"><title>{caption}</title>'+''.join(paths)+'</svg>\n',encoding='utf-8')


def preview(path,target,first,second,args,title):
    im=Image.new('RGB',(1400,840),'#F5F7FA')
    d=ImageDraw.Draw(im)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19) if sys.platform=='win32' else ImageFont.load_default(size=19)
    bold=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',27) if sys.platform=='win32' else ImageFont.load_default(size=27)
    d.text((35,20),title,fill='#152938',font=bold)
    for ox,geom,label in [(35,target,'LEARNED LAYOUT + EDGE GUARD'),(495,first,'ACTUAL SINGLE-MASK OPENINGS'),(955,second,'BLOCKED BY SUPPORT BRIDGES')]:
        oy,scale=140,1.27
        d.text((ox,95),label,fill='#087F8C',font=font)
        d.rectangle((ox,oy,ox+args.width*scale,oy+args.width*scale),fill='#DDE5EC',outline='#152938',width=2)
        for p in polygons(geom):
            d.polygon([(ox+x*scale,oy+(args.width-y)*scale) for x,y in p.exterior.coords],fill='#F8C94E')
            for ring in p.interiors:
                d.polygon([(ox+x*scale,oy+(args.width-y)*scale) for x,y in ring.coords],fill='#DDE5EC')
        mid=args.width/2*scale
        d.line((ox+mid,oy,ox+mid,oy+args.width*scale),fill='#087F8C',width=2)
        d.line((ox,oy+mid,ox+args.width*scale,oy+mid),fill='#087F8C',width=2)
        d.text((ox+8,oy+8),'TL',fill='#152938',font=font)
        d.text((ox+330,oy+8),'TR',fill='#152938',font=font)
        d.text((ox+8,oy+355),'BL',fill='#152938',font=font)
        d.text((ox+330,oy+355),'BR',fill='#152938',font=font)
    lines=[
        'Front / paint-side view. Yellow = paint openings; gray = blocked face.',
        f'12 in = {args.width:g} mm across flats. Outer apron {args.apron:g} mm. Face {args.thickness:g} mm.',
        'ONE mask per model, FOUR quadrants. No touch-up masks or extra paint passes.',
        'Centerline/ruler marks are blind grooves. Mounting-hole positions are NOT measured.',
        'Print paint-facing flat surface on bed; edge-registration lips point UP during printing.',
        'Do not mirror the files. During use, turn the lips toward the sign.',
    ]
    for i,line in enumerate(lines):
        d.text((35,570+i*37),line,fill='#526576',font=font)
    im.save(path)


def generate(args):
    """Build five single-pass masks and verify geometry before packaging 20 STLs.

    Original, edge-protected, and actual bridged paint areas are recorded
    separately. No renderer score certifies the fabricated variant's success.
    """
    root=args.source_root.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    patterns_dir=args.patterns_dir
    # Frozen, small snapshots make fabrication reproducible on a clean clone.
    # Re-selecting a minimum from a new local result pool requires an explicit
    # flag so a peer cannot accidentally change the physical study's layout.
    frozen=root/'data/patches/dirp_best_available'
    if patterns_dir is None and not args.discover_saved_runs and frozen.is_dir():
        patterns_dir=frozen
    if patterns_dir:
        selected={m:json.loads((patterns_dir/m/'selected_pattern.json').read_text(encoding='utf-8')) for m in MODEL_DIRS}
    else:
        selected=select_patterns(root)
    sign_path=args.sign_image or root/'data/stop_sign.png'
    sign=Image.open(sign_path).convert('RGBA')
    alpha,a=alpha_geometry(sign,args.width)
    if sign.size!=(265,265):
        raise ValueError('Saved DIRP traces require the original 265 x 265 sign asset')
    # Protect a physical perimeter in addition to the apron. Explicitly record
    # that this modifies trained edge cells; no hidden claim of exact reproduction.
    cut=(1-1/math.sqrt(2))*args.width
    w=args.width
    octagon=Polygon([(cut,0),(w-cut,0),(w,cut),(w,w-cut),(w-cut,w),(cut,w),(0,w-cut),(0,cut)])
    printable_sign=octagon.buffer(-args.edge_guard,join_style='mitre')
    full=box(-args.apron,-args.apron,w+args.apron,w+args.apron)
    mid=w/2
    regions={'TL':box(-args.apron,mid,mid,w+args.apron),
             'TR':box(mid,mid,w+args.apron,w+args.apron),
             'BL':box(-args.apron,-args.apron,mid,mid),
             'BR':box(mid,-args.apron,w+args.apron,mid)}
    model_manifests=[]
    for model,selection in selected.items():
        directory=out/model
        directory.mkdir(exist_ok=True)
        write_json(directory/'selected_pattern.json',selection)
        rawtarget=patch_geometry(selection['episode']['trace']['selected_indices'],alpha,a,w)
        target=rawtarget.intersection(printable_sign)
        pass1,pass2,partfiles=[],[],[]
        for q,region in regions.items():
            holes=target.intersection(region)
            cover=reinforce_grid_nodes(region.difference(holes),holes,region,w,args.bridge_width)
            main,nbridges=connect_cover(cover,region,args.bridge_width)
            main_open=region.difference(main)
            second_open=holes.difference(main_open)
            if main_open.union(second_open).symmetric_difference(holes).area>1e-6:
                raise RuntimeError('Opening plus bridge exclusion does not match target')
            pass1.append(main_open)
            pass2.append(second_open)
            stages=[('SINGLE_MASK',main)]
            for stage,poly in stages:
                code=list(MODEL_DIRS).index(model)+1
                mesh,origin=make_mesh(poly,region,args,q,code)
                name=f'{model}_{q}.stl'
                file=directory/name
                mesh.export(file)
                reloaded=trimesh.load_mesh(file,process=True)
                if not reloaded.is_watertight or not reloaded.is_winding_consistent or len(reloaded.split(only_watertight=False))!=1:
                    raise RuntimeError(f'Binary STL round-trip failed: {file}')
                if not np.allclose(mesh.extents,reloaded.extents,atol=1e-3):
                    raise RuntimeError('STL scale changed on export')
                solid=manifold3d.Manifold(manifold3d.Mesh(
                    vert_properties=np.asarray(reloaded.vertices,dtype=np.float32),
                    tri_verts=np.asarray(reloaded.faces,dtype=np.uint32)))
                contours=solid.slice(args.lip_depth+args.thickness*.2).to_polygons()
                actual_section=Polygon()
                for ring in contours:
                    # The exported parts were moved to local origins; map back
                    # into the common sign coordinates before the footprint check.
                    pts=np.asarray(ring)+np.asarray(origin[:2])
                    actual_section=actual_section.symmetric_difference(Polygon(pts))
                section_error=actual_section.symmetric_difference(poly).area
                if section_error>.10:
                    raise RuntimeError(f'STL does not match intended cover: {section_error} mm2')
                partfiles.append({'file':name,'pass':stage,'quadrant':q,
                    'engraved_part_code':f'{code}{q}',
                    'sha256':digest(file),'size_mm':mesh.extents.tolist(),
                    'assembly_origin_xyz_mm':origin,'triangles':len(mesh.faces),
                    'watertight':True,'winding_consistent':True,'connected_components':1,
                    'added_island_bridges':nbridges,
                    'mesh_volume_mm3':float(mesh.volume),
                    'roundtrip_cross_section_difference_mm2':section_error,
                    'estimated_solid_PLA_grams_at_1_24_g_cm3':float(mesh.volume/1000*1.24)})
        first,second=unary_union(pass1),unary_union(pass2)
        assert first.union(second).symmetric_difference(target).area<1e-6
        svg_file(directory/'exact_saved_patch_reference.svg',full.difference(rawtarget),w,args.apron,'Unmodified saved-layout cover reference')
        svg_file(directory/'ACTUAL_MASK_assembly.svg',full.difference(first),w,args.apron,'Actual single-pass cover with support bridges')
        preview(directory/'ASSEMBLY_AND_PAINT_PASSES.png',target,first,second,args,
                f'{model.upper()} | DIRP saved episode {selection["episode"]["episode_index"]}')
        manifest={'model':model,'selection':selection,'source_sign_sha256':digest(sign_path),
            'sign_width_and_height_mm':w,'nominal_physical_outline':'regular octagon; verify actual corner cuts',
            'full_square_cover_width_mm':w+2*args.apron,'face_thickness_mm':args.thickness,
            'registration_lip_depth_mm':args.lip_depth,'edge_clearance_each_side_mm':args.clearance,
            'bridge_width_mm':args.bridge_width,'edge_protection_mm':args.edge_guard,
            'raw_trained_patch_area_mm2':rawtarget.area,'fabrication_target_area_mm2':target.area,
            'edge_protection_removed_area_mm2':rawtarget.difference(target).area,
            'actual_single_mask_paint_area_mm2':first.area,
            'support_bridges_blocked_area_mm2':second.area,
            'fraction_of_edge_guarded_target_retained':first.area/target.area,
            'fabrication_target_fraction_of_nominal_octagon':target.area/octagon.area,
            'original_vs_actual_mask_difference_mm2':rawtarget.symmetric_difference(first).area,
            'actual_mask_adds_paint_outside_saved_pattern_mm2':first.difference(rawtarget).area,
            'hole_positions_status':'UNMEASURED. Only centerline and blind ruler marks, no guessed mounting holes.',
            'coordinate_frame':'assembly x right, y up, origin lower-left of sign, +Z paint-facing; quadrant codes refer to front view',
            'parts':partfiles}
        if first.difference(rawtarget).area>1e-6:
            raise RuntimeError('Mask added paint outside the saved patch')
        write_json(directory/'PRINT_MANIFEST.json',manifest)
        model_manifests.append(manifest)
        print(f'{model}: {len(partfiles)} connected, watertight STLs; source episode {selection["episode"]["episode_index"]}',flush=True)

    shutil.copy2(sign_path,out/'SOURCE_SIGN_ALPHA_REFERENCE.png')
    script_copy=out/'build_dirp_print_kits.py'
    if Path(__file__).resolve()!=script_copy.resolve():
        shutil.copy2(__file__,script_copy)
    report={'models':list(selected),'excluded_models':['yolo8'],
            'parts':sum(len(m['parts']) for m in model_manifests),
            'estimated_total_solid_PLA_grams':sum(p['estimated_solid_PLA_grams_at_1_24_g_cm3'] for m in model_manifests for p in m['parts']),
            'required_build_xy_mm':max(max(p['size_mm'][:2]) for m in model_manifests for p in m['parts']),
            'mounting_hole_alignment':'pending measurement; centerline/edge registration only',
            'geometry_validation':'all STLs reloaded and checked for watertightness, consistent winding, positive volume, one connected body, and scale',
            'configs':{k:v for k,v in vars(args).items() if isinstance(v,(str,int,float,bool))}}
    write_json(out/'BUILD_REPORT.json',report)
    # Geometry checks and material compatibility still require a real test fit.
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():
                z.write(f,arcname=out.name+'/'+f.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert sum(n.endswith('.stl') for n in z.namelist())==report['parts']==20
        assert not any('touchup' in n.lower() for n in z.namelist())
        assert not any('/yolo8/' in n.lower() for n in z.namelist())
    print(f'ZIP: {archive}\nLargest part XY: {report["required_build_xy_mm"]:.3f} mm',flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,default=ROOT)
    p.add_argument('--patterns-dir',type=Path)
    p.add_argument('--discover-saved-runs',action='store_true',help='Explicitly select best recoverable traces from local runs instead of frozen snapshots')
    p.add_argument('--sign-image',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'print_handoff/DIRP_12in_One_Mask_Per_Model')
    p.add_argument('--width',type=float,default=304.8)
    p.add_argument('--apron',type=float,default=8.)
    p.add_argument('--thickness',type=float,default=1.2)
    p.add_argument('--lip-depth',type=float,default=3.)
    p.add_argument('--lip-wall',type=float,default=1.6)
    p.add_argument('--clearance',type=float,default=.6)
    p.add_argument('--bridge-width',type=float,default=1.2)
    p.add_argument('--edge-guard',type=float,default=2.)
    return p


if __name__=='__main__':
    args=parser().parse_args()
    if args.patterns_dir and args.discover_saved_runs:
        raise ValueError('Choose frozen/custom patterns or saved-run discovery, not both')
    for k in ['width','apron','thickness','lip_depth','lip_wall','clearance','bridge_width']:
        if not math.isfinite(getattr(args,k)) or getattr(args,k)<=0:
            raise ValueError(f'{k} must be finite and positive')
    if not math.isfinite(args.edge_guard) or not 0<=args.edge_guard<args.width/4:
        raise ValueError('Invalid edge guard')
    if args.thickness<.6:
        raise ValueError('Face thickness must be at least 0.6 mm for the blind grooves')
    if args.apron<args.clearance+args.lip_wall:
        raise ValueError('Apron must contain the registration walls and clearance')
    generate(args)
