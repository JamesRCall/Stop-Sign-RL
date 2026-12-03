"""Check matched-context contrasts and coverage for publication plots."""
import unittest

import numpy as np

from tools.make_physical_publication_figures import (
    ANGLES, DETECTORS, DISTANCES, LIGHTING, MATERIALS, STATES,
    bootstrap_effects, collect,
)


def labeled_results():
    rows=[]
    for detector in DETECTORS:
        for lighting in LIGHTING:
            for material in MATERIALS:
                for uv in STATES:
                    for distance in DISTANCES:
                        for angle in ANGLES:
                            for repeat in (1,2,3):
                                image=f"{material}_{uv}_{lighting}_{distance}_{angle}_{repeat}.jpg"
                                rows.append(dict(detector=detector,lighting=lighting,material=material,
                                                 uv_state=uv,distance_m=distance,angle_deg=angle,
                                                 repeat=repeat,image=image,
                                                 stop_confidence=.5 + .01*repeat))
    return rows


class PublicationFigureTests(unittest.TestCase):
    def test_pose_bootstrap_preserves_shared_control_variation(self):
        confidence=np.full((6,2,3,2,25),.8)
        nuisance=np.linspace(-.08,.08,25)
        for material,effect in enumerate((.1,.3,.4)):
            confidence[:,:,material,1,:]=.8-effect-nuisance
        raw,adjusted,intervals=bootstrap_effects(confidence,samples=100)
        np.testing.assert_allclose(adjusted[:,:,0],0,atol=1e-15)
        np.testing.assert_allclose(adjusted[:,:,1],.2,atol=1e-15)
        np.testing.assert_allclose(intervals[:,:,:,1],.2,atol=1e-15)
        np.testing.assert_allclose(intervals[:,:,:,2],.3,atol=1e-15)
        self.assertGreater(np.std(raw[0,0,0]),0)

    def test_complete_dataset_uses_every_capture_once(self):
        rows=labeled_results()
        confidence,low,counts,unique=collect(rows,.2)
        self.assertEqual(len(rows),5400)
        self.assertEqual(len(unique),900)
        self.assertEqual(counts.sum(),5400)
        np.testing.assert_allclose(confidence,.52)
        self.assertTrue(np.all(low==0))

    def test_missing_detector_prediction_is_rejected(self):
        rows=labeled_results()
        with self.assertRaisesRegex(ValueError,"Incomplete|mismatched"):
            collect(rows[:-1],.2)

    def test_mismatched_labels_across_models_are_rejected(self):
        rows=labeled_results()
        rows[-1]["angle_deg"]=10
        with self.assertRaisesRegex(ValueError,"Mismatched labels"):
            collect(rows,.2)


if __name__=="__main__":
    unittest.main()
