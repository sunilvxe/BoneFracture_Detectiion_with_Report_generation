from fastapi import FastAPI, File, UploadFile, HTTPException ,Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, ListFlowable
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak
from reportlab.platypus import HRFlowable
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle
from reportlab.lib import colors

from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from fastapi.middleware.cors import CORSMiddleware

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

pdfmetrics.registerFont(TTFont('OdiaFont', 'NotoSansOriya-Regular.ttf'))


app = FastAPI(title="Bone Fracture Detection API")


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Load YOLO model
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)


# Fracture information database
FRACTURE_INFO = {
  "Comminuted": {
    "description": "A comminuted fracture is a severe bone injury where the bone shatters into three or more separate fragments. This complex fracture pattern typically results from extreme high-energy trauma that delivers massive force to the bone, overwhelming its structural integrity. The multiple bone fragments create significant challenges for proper healing, as maintaining alignment becomes difficult without surgical stabilization. These fractures often involve extensive soft tissue damage and require comprehensive orthopedic management to achieve optimal recovery outcomes.",
    "symptoms": [
      "Intense, debilitating pain at the fracture site that dramatically worsens with any attempted movement or application of pressure due to multiple bone fragments irritating nerve endings.",
      "Pronounced visible deformity where the affected area appears grossly misshapen, irregular, or shortened because of the bone fragmentation and displacement.",
      "Complete functional impairment with inability to bear weight or use the injured limb due to both extreme pain and mechanical instability from the fragmented bone structure.",
      "Extensive bruising (ecchymosis) and profound tenderness surrounding the fracture area resulting from significant internal bleeding and soft tissue trauma accompanying the bone shattering.",
      "Audible crepitus or grinding sensation during minimal movement caused by the rough edges of multiple bone fragments rubbing against each other within the tissue."
    ],
    "causes": [
      "High-velocity trauma incidents including motor vehicle collisions, industrial accidents, or falls from substantial heights that deliver massive kinetic energy to the bone.",
      "Direct, high-impact blows from heavy objects or during contact sports that concentrate tremendous force on a specific bone area.",
      "Severe crushing injuries where bones are compressed between two hard surfaces, such as in industrial accidents or building collapses.",
      "Pathological bone conditions like advanced osteoporosis, bone cysts, or bone metastases that severely weaken bone architecture, making fractures possible with minimal trauma."
    ],
    "risk_factors": [
      "Advanced age with associated osteoporosis and decreased bone density",
      "Participation in high-impact sports or extreme physical activities",
      "Occupational hazards involving heavy machinery or construction work",
      "Motor vehicle accidents without proper safety restraints",
      "Metabolic bone diseases or nutritional deficiencies affecting bone strength",
      "Previous history of fractures or bone conditions",
      "Medications like long-term corticosteroids that weaken bone structure"
    ],
    "treatment": [
      "Immediate emergency immobilization using rigid splints or traction devices to prevent further tissue damage and bone fragment displacement while awaiting definitive treatment.",
      "Surgical intervention is almost always required, typically involving Open Reduction Internal Fixation (ORIF) procedures to meticulously reconstruct the bone anatomy.",
      "Sophisticated internal fixation using specialized locking plates, multiple interlocking screws, or intramedullary rods to provide stable three-dimensional support for the bone fragments.",
      "Comprehensive physical therapy program lasting several months to gradually restore muscle strength, joint mobility, and functional movement patterns while protecting the healing bone.",
      "Aggressive pain management protocol using multimodal analgesia including opioids, NSAIDs, and adjunct medications to ensure patient comfort and enable participation in rehabilitation."
    ],
    "prevention": [
      "Consistent use of appropriate protective equipment including helmets, pads, and braces during high-risk sports and recreational activities.",
      "Strict adherence to vehicular safety measures including seatbelts, airbags, and proper child restraint systems to minimize trauma during accidents.",
      "Proactive bone health maintenance through adequate calcium (1000-1200mg daily) and vitamin D (800-1000 IU daily) intake combined with regular weight-bearing exercises.",
      "Implementation of comprehensive fall-prevention strategies for elderly individuals including home safety modifications, balance training, and vision correction.",
      "Workplace safety compliance with proper training, protective gear, and adherence to safety protocols in high-risk occupations."
    ],
    "severity": "High",
    "healing_time": "4-6 months"
  },


  "Greenstick": {
    "description": "A greenstick fracture represents an incomplete fracture pattern where the bone bends and develops a crack on the convex side, similar to how a fresh green twig breaks. This fracture type occurs almost exclusively in children due to the greater plasticity and higher collagen content of their developing bones. The periosteum (bone covering) often remains intact on the concave side, providing natural stability and facilitating rapid healing with minimal intervention in most cases.",
    "symptoms": [
      "Mild to moderate pain that is typically localized to the fracture site and increases with specific movements or direct pressure on the affected area.",
      "Subtle swelling and mild inflammation around the injury site, usually less pronounced than with complete fractures due to the incomplete nature of the break.",
      "Guarded movement or reluctance to use the injured limb normally, though some functional ability may be preserved depending on fracture stability.",
      "Visible bending or angulation deformity at the fracture site where the bone maintains continuity but appears curved or misaligned.",
      "Localized tenderness precisely at the fracture line that can be pinpointed during physical examination with careful palpation."
    ],
    "causes": [
      "Common childhood falls during play activities, sports participation, or recreational pursuits where forces are applied gradually rather than suddenly.",
      "Sports-related injuries involving sudden twisting motions or indirect impacts that create bending forces on vulnerable limbs.",
      "Direct impact on flexible, developing bones that have not yet achieved full mineralization and cortical thickness of adult bones.",
      "Age-specific vulnerability in children under 10 years, whose bones contain more porous woven bone and have active growth plates that influence fracture patterns."
    ],
    "risk_factors": [
      "Early childhood (typically under 10 years) with incompletely mineralized bones",
      "High participation levels in sports and physical activities",
      "Developmental conditions affecting bone strength or coordination",
      "Nutritional deficiencies affecting bone development",
      "Previous history of incomplete fractures"
    ],
    "treatment": [
      "Conservative immobilization using fiberglass or plaster casts for 4-6 weeks to maintain anatomical position and allow natural bone remodeling to occur.",
      "Non-surgical management is standard treatment since the intact periosteum provides inherent stability and the bone's growth potential facilitates remodeling.",
      "Simple analgesic medications such as acetaminophen or ibuprofen to manage discomfort during the initial healing phase.",
      "Serial radiographic monitoring at 1-2 week intervals initially to ensure maintained alignment and evaluate callus formation progression.",
      "Gradual reintegration to normal activities following cast removal, with temporary activity modifications to prevent re-injury during the strengthening phase."
    ],
    "prevention": [
      "Adequate adult supervision during playground activities, sports participation, and recreational pursuits to ensure age-appropriate challenges.",
      "Proper fitting of protective equipment including wrist guards, knee pads, and helmets during wheeled sports and high-activity play.",
      "Environmental safety modifications including soft playground surfaces, safety gates, and hazard removal in common play areas.",
      "Nutritional optimization with balanced diet rich in calcium, phosphorus, and vitamin D to support normal bone development and mineralization."
    ],
    "severity": "Low to Moderate",
    "healing_time": "3-6 weeks"
  },


  "Healthy": {
    "description": "Healthy bone tissue demonstrates normal anatomical structure, physiological composition, and biochemical integrity without evidence of fractures, deformities, or pathological conditions. Healthy bones maintain optimal density, appropriate mechanical strength, and normal metabolic activity through balanced remodeling processes. They provide structural support, protect vital organs, facilitate movement, and serve as mineral reservoirs while responding appropriately to mechanical stresses and healing efficiently when injured.",
    "symptoms": [
      "Complete absence of pain, discomfort, or abnormal sensations in the skeletal system during rest or activity.",
      "Full, unrestricted range of motion at all joints without limitations, stiffness, or mechanical impediments.",
      "Normal anatomical contours without visible swelling, bruising, deformities, or asymmetry compared to contralateral limbs.",
      "Radiographic confirmation of normal bone architecture with appropriate cortical thickness, trabecular pattern, and bone density measurements within expected ranges."
    ],
    "causes": [
      "Not applicable - bone health represents the normal physiological state maintained through proper biomechanics, nutrition, and lifestyle factors rather than resulting from specific causative events."
    ],
    "risk_factors": [
      "Family history of osteoporosis or bone disorders",
      "Sedentary lifestyle with minimal weight-bearing activity",
      "Nutritional deficiencies particularly in calcium and vitamin D",
      "Smoking tobacco products or excessive alcohol consumption",
      "Advanced age with natural bone density decline",
      "Certain medications affecting bone metabolism",
      "Endocrine disorders impacting calcium regulation"
    ],
    "treatment": [
      "No medical intervention required for normally functioning healthy bone tissue."
    ],
    "prevention": [
      "Regular participation in weight-bearing exercises (walking, running, resistance training) and impact activities to stimulate bone remodeling and maintain density.",
      "Consumption of bone-supportive nutrients including adequate calcium (1000-1200mg daily), vitamin D (600-800 IU daily), protein, and micronutrients through balanced diet or supplementation.",
      "Avoidance of bone-toxic behaviors including tobacco use, excessive alcohol consumption (more than 2 drinks daily), and chronic dieting practices.",
      "Routine health assessments including bone density screening when age-appropriate and monitoring of nutritional parameters affecting bone metabolism.",
      "Implementation of general safety practices including fall prevention, proper footwear, and environmental modifications to minimize fracture risk during daily activities."
    ],
    "severity": "None",
    "healing_time": "N/A"
  },


  "Linear": {
    "description": "A linear fracture presents as a straight, narrow fracture line that extends through part of the bone cortex without causing significant displacement or fragmentation. This simple fracture pattern typically results from low-energy trauma and maintains normal bone alignment due to the minimal force involved. The fracture line runs parallel to the bone's long axis in many cases and represents one of the most favorable fracture patterns for uncomplicated healing with conservative management.",
    "symptoms": [
      "Well-localized pain confined specifically to the fracture line that typically worsens with direct pressure or specific movements that stress the fracture site.",
      "Minimal to moderate swelling that develops gradually following injury and usually remains localized without extensive soft tissue involvement.",
      "Pain exacerbation with focused pressure application directly over the fracture line, helping to clinically localize the injury during examination.",
      "Preserved ability to move the affected limb, though movement may be limited by discomfort rather than mechanical instability.",
      "Absence of visible deformity or obvious malalignment since the bone maintains its normal anatomical position and contour."
    ],
    "causes": [
      "Low-energy trauma incidents such as slips, trips, or falls from standing height that generate insufficient force to cause complete displacement.",
      "Repetitive stress or overuse injuries where cumulative microtrauma eventually creates a discrete fracture line in otherwise healthy bone.",
      "Minor direct impacts from sports collisions, accidental bumps, or low-velocity accidents that transfer limited energy to the skeletal system."
    ],
    "risk_factors": [
      "Participation in running or jumping sports without proper conditioning",
      "Sudden increases in activity intensity or duration",
      "Biomechanical abnormalities affecting weight distribution",
      "Hard training surfaces or inappropriate footwear",
      "Previous stress fracture history"
    ],
    "treatment": [
      "Protective immobilization using casts, braces, or splints for 4-8 weeks depending on the specific bone involved and patient characteristics.",
      "Relative rest with activity modification to eliminate stress across the fracture line while maintaining general mobility and function.",
      "Simple analgesic medications including acetaminophen or NSAIDs to manage discomfort, particularly during the initial inflammatory phase.",
      "Adjunctive cryotherapy (ice application) during the first 48-72 hours to control swelling and provide modest analgesic effects.",
      "Surgical intervention is rarely indicated unless secondary displacement occurs or healing complications develop during follow-up."
    ],
    "prevention": [
      "Proper warm-up routines and gradual activity progression to prepare bones for increased mechanical demands and prevent stress concentration.",
      "Avoidance of repetitive overuse patterns through activity variation, cross-training, and adequate recovery periods between training sessions.",
      "Appropriate protective equipment selection for specific activities including supportive footwear, shin guards, or padding as indicated.",
      "Strengthening exercises targeting muscles surrounding vulnerable bones to provide dynamic support and distribute mechanical loads more effectively."
    ],
    "severity": "Low to Moderate",
    "healing_time": "4-8 weeks"
  },


  "Oblique": {
    "description": "An oblique fracture is characterized by a diagonal fracture line that crosses the bone at an angle between 30-60 degrees relative to the long axis. This fracture pattern typically results from combined axial loading and rotational forces that create shear stress within the bone structure. The angled fracture line provides greater surface area for healing compared to transverse fractures but may demonstrate inherent instability due to the tendency for fragments to slide along the oblique plane.",
    "symptoms": [
      "Moderate to severe pain that localizes to the fracture site and typically increases with rotational movements or angular stresses on the limb.",
      "Progressive swelling and bruising that develops along the path of the diagonal fracture line due to periosteal stripping and soft tissue injury.",
      "Significant functional impairment with difficulty performing normal limb movements, particularly those involving rotation or angular forces.",
      "Focal tenderness that can be traced along the oblique fracture path during careful physical examination of the injured area.",
      "Potential for subtle deformity or shortening in some cases, though significant displacement is uncommon without higher energy mechanisms."
    ],
    "causes": [
      "Angled falls where the body twists during impact, creating combined compression and rotational forces on the weight-bearing bones.",
      "Direct impacts applied at an angle to the bone rather than perpendicularly, generating shear forces within the bone structure.",
      "Sports injuries involving planted feet with rotational body movements, commonly seen in football, soccer, or skiing accidents.",
      "Occupational or accident scenarios where limbs are trapped and twisted, applying torsional stress to bone structures."
    ],
    "risk_factors": [
      "Participation in cutting or pivoting sports",
      "Previous orthopedic injuries affecting joint stability",
      "Occupations requiring ladder use or working at heights",
      "Slippery surface conditions or uneven terrain",
      "Poor proprioception or balance issues"
    ],
    "treatment": [
      "Extended cast immobilization for 6-12 weeks to maintain reduction and prevent displacement along the oblique fracture plane.",
      "Possible surgical intervention with internal fixation if the fracture demonstrates instability, significant displacement, or involves intra-articular extension.",
      "Multimodal pain management strategies including medications and positioning to maintain comfort during the prolonged healing period.",
      "Regular radiographic assessment typically at 2-week intervals initially to monitor maintenance of reduction and early callus formation.",
      "Structured physical therapy program following adequate healing to restore joint mobility, muscle strength, and functional movement patterns."
    ],
    "prevention": [
      "Conscious maintenance of proper body mechanics during sports, work, and daily activities to minimize torsional stresses on bones.",
      "Comprehensive strengthening programs focusing on muscles that stabilize joints and control rotational movements.",
      "Environmental safety improvements including handrail installation, non-slip surfaces, and adequate lighting in living and working spaces.",
      "Balance and proprioception training to improve body control during unexpected movements or potential fall scenarios."
    ],
    "severity": "Moderate",
    "healing_time": "6-12 weeks"
  },


  "Oblique Displaced": {
    "description": "An oblique displaced fracture represents a severe injury where the bone breaks diagonally and the fragments become misaligned, often with overriding or significant gap formation. This injury pattern combines the inherent instability of oblique fractures with the complexity of displacement, frequently resulting from higher energy trauma. The displacement creates additional challenges including potential soft tissue interposition, compromised vascular supply, and increased risk of malunion without appropriate reduction.",
    "symptoms": [
      "Immediate, severe pain at the fracture site that is typically constant and dramatically exacerbated by any movement or attempted weight-bearing.",
      "Obvious visible deformity with abnormal angulation, shortening, or rotational malalignment of the affected limb segment.",
      "Complete functional loss with inability to bear weight or perform any meaningful movement of the injured extremity.",
      "Potential for open wounds where bone fragments penetrate through skin layers, creating communication with the external environment.",
      "Neurological symptoms including numbness, tingling, or motor weakness if displaced fragments compress or injure adjacent peripheral nerves."
    ],
    "causes": [
      "High-energy trauma mechanisms including motor vehicle collisions, high-velocity sports impacts, or falls from significant heights.",
      "Severe twisting injuries where rotational forces exceed tissue tolerance, such as those occurring in skiing, football, or industrial accidents.",
      "Direct high-impact blows applied at an angle to the bone, generating sufficient energy to cause both fracture and displacement simultaneously."
    ],
    "risk_factors": [
      "Non-use of safety equipment during high-risk activities",
      "Previous fractures in the same anatomical region",
      "Osteoporosis or other bone-weakening conditions",
      "Participation in extreme sports without proper training",
      "Alcohol or drug impairment affecting coordination and judgment"
    ],
    "treatment": [
      "Emergency surgical intervention requiring open reduction to anatomically realign the displaced bone fragments under direct visualization.",
      "Rigid internal fixation using specialized angled blades, compression screws, or locking plates designed to neutralize shear forces across the oblique fracture plane.",
      "Prolonged protected immobilization postoperatively to allow bridging callus formation while protecting the fixation construct during early healing.",
      "Intensive rehabilitation program progressing from passive range of motion to active strengthening and eventually functional retraining over several months.",
      "Comprehensive pain management and complication monitoring for conditions like compartment syndrome, nonunion, or hardware failure."
    ],
    "prevention": [
      "Strict adherence to proper techniques and safety protocols during sports training and competition, particularly for high-risk maneuvers.",
      "Avoidance of high-risk recreational activities without appropriate skill development, physical conditioning, and safety equipment.",
      "Consistent use of situation-appropriate protective equipment including helmets, pads, and braces during activities with injury potential.",
      "Proactive management of bone health through nutrition, exercise, and medical treatment of underlying conditions that compromise bone strength."
    ],
    "severity": "High",
    "healing_time": "3-6 months"
  },


  "Segmental": {
    "description": "A segmental fracture represents one of the most severe fracture patterns where a single bone is fractured in two distinct locations, creating an isolated central bone fragment that is completely detached from both ends. This injury pattern inherently creates significant instability and typically results from extremely high-energy trauma that delivers multiple impact forces or massive single energy transfer. The intermediate segment often suffers compromised blood supply, increasing risks for delayed union, nonunion, or avascular necrosis.",
    "symptoms": [
      "Excruciating, unbearable pain at multiple sites along the bone due to fractures at two separate locations and extensive soft tissue disruption.",
      "Gross visible deformity with obvious shortening, angulation, or abnormal mobility at the fracture sites that is readily apparent even to untrained observers.",
      "Complete loss of structural integrity with inability to perform any functional movement or bear even minimal weight on the affected extremity.",
      "High risk for compartment syndrome development due to extensive tissue swelling within confined anatomical compartments, potentially compromising circulation."
    ],
    "causes": [
      "Extreme high-energy trauma including high-speed motor vehicle accidents, pedestrian-vehicle impacts, or falls from extreme heights.",
      "Multiple impact mechanisms where the same bone sustains sequential traumatic forces from different directions or at different locations.",
      "Severe crushing injuries where massive external forces are applied to limbs, such as in industrial accidents, building collapses, or heavy machinery incidents."
    ],
    "risk_factors": [
      "Non-use of seatbelts or proper safety restraints in vehicles",
      "Working at extreme heights without fall protection",
      "Alcohol or drug impairment contributing to high-risk behaviors",
      "Previous bone conditions weakening structural integrity",
      "Participation in extreme sports without safety measures"
    ],
    "treatment": [
      "Emergency surgical management almost universally required, often involving multiple procedures to address both fracture sites and associated injuries.",
      "Sophisticated internal fixation techniques using intramedullary nailing, bridging plates, or combination constructs to stabilize both fracture levels simultaneously.",
      "Extended protected weight-bearing restrictions typically lasting 3-6 months to prevent hardware failure and allow sequential healing at both fracture sites.",
      "Possible bone grafting procedures to augment healing potential, particularly for the intermediate segment with compromised vascularity.",
      "Prolonged comprehensive rehabilitation spanning 6-12 months to address muscle atrophy, joint stiffness, and functional deficits resulting from the severe injury."
    ],
    "prevention": [
      "Consistent use of comprehensive vehicular safety systems including seatbelts, airbags, and appropriate child safety seats during all travel.",
      "Strict adherence to workplace safety protocols including fall protection, machinery guards, and proper safety training in high-risk occupations.",
      "Utilization of appropriate personal protective equipment including harnesses, helmets, and protective clothing in environments with injury potential.",
      "Avoidance of unnecessarily risky behaviors and situations where extreme trauma mechanisms are likely to occur without proper preparation and protection."
    ],
    "severity": "Very High",
    "healing_time": "6-12 months"
  },


  "Spiral": {
    "description": "A spiral fracture is characterized by a helical fracture line that winds around the bone shaft, typically resulting from torsional forces where one end of the bone remains fixed while the other end rotates. This creates a long, curved fracture pattern that follows the path of least resistance through the bone cortex. The extensive fracture surface area can promote healing but may also create instability if reduction is not properly maintained.",
    "symptoms": [
      "Severe, sharp pain that is particularly intense during any rotational movement of the affected limb due to shearing forces across the spiral fracture line.",
      "Progressive swelling that extends along much of the bone shaft following the path of the spiral fracture due to extensive periosteal elevation.",
      "Complete inability to perform rotational movements with the affected limb due to both pain and mechanical instability from the spiral fracture pattern.",
      "Potential for visible deformity or shortening if the fracture becomes displaced, though non-displaced spiral fractures may show minimal visible changes.",
      "Protective muscle spasms in surrounding muscle groups that attempt to splint the fracture fragments and minimize painful movement."
    ],
    "causes": [
      "Classic twisting injuries where the foot or hand remains planted while the body rotates, commonly occurring in skiing, skating, or football injuries.",
      "Forced rotational trauma where external forces apply torsion to limbs, such as in wrestling, martial arts, or industrial accidents.",
      "In pediatric populations, spiral fractures may raise suspicion for non-accidental trauma when the mechanism doesn't match the developmental capabilities or reported history."
    ],
    "risk_factors": [
      "Participation in sports requiring sudden direction changes or pivoting",
      "Previous ankle or knee injuries affecting joint stability",
      "Wearing inappropriate footwear for specific activities",
      "Fatigue or dehydration impairing coordination and reaction time",
      "Slippery or uneven surface conditions"
    ],
    "treatment": [
      "Frequent requirement for surgical stabilization due to the inherent instability of spiral fractures and their tendency to shorten or rotate.",
      "Internal fixation techniques often utilizing intramedullary nailing or multiple lag screws to compress the long spiral fracture line.",
      "Postoperative immobilization with casts or braces for 8-12 weeks to protect the fixation and allow bridging callus formation across the extensive fracture surface.",
      "Gradual progression to weight-bearing and rotational stresses under therapeutic guidance, typically beginning 6-12 weeks postoperatively.",
      "Comprehensive pain management and close monitoring for complications including rotational malalignment, delayed union, or nerve irritation."
    ],
    "prevention": [
      "Proper technique training for sports involving cutting, pivoting, or rotational movements to ensure biomechanically sound movement patterns.",
      "Consistent use of sport-specific protective equipment including appropriate footwear with adequate traction and support.",
      "Targeted strengthening programs for muscles that control rotational movements and provide dynamic joint stabilization.",
      "Avoidance of situations where the foot becomes planted during falls, instead learning proper falling techniques to release rotational forces."
    ],
    "severity": "Moderate to High",
    "healing_time": "8-12 weeks"
  },


  "Transverse": {
    "description": "A transverse fracture presents as a straight fracture line that runs perpendicular (90 degrees) to the long axis of the bone, typically resulting from direct bending forces or three-point loading mechanisms. This fracture pattern creates inherent biomechanical stability when reduced, as the broad, flat fracture surfaces resist shortening and interlock well. The perpendicular orientation provides excellent compression potential but may heal slower than oblique fractures due to smaller surface area for healing.",
    "symptoms": [
      "Sharp, well-localized pain precisely at the fracture site that characteristically worsens with bending stresses or direct pressure over the fracture line.",
      "Moderate swelling and tenderness that remains relatively localized to the immediate fracture area without extensive proximal or distal extension.",
      "Significant difficulty with weight-bearing or functional use of the affected limb due to pain and mechanical weakness at the fracture site.",
      "Minimal visible deformity in non-displaced cases, as the bone typically maintains its length and alignment despite the complete cortical disruption.",
      "Pain exacerbation with specific movements that create bending moments across the fracture site, helping to clinically identify the injury pattern."
    ],
    "causes": [
      "Direct perpendicular impact to the bone from objects, falls, or collisions that create pure bending forces without significant rotational components.",
      "Classic fall mechanisms on outstretched hands where bending forces concentrate at the mid-shaft of forearm bones or clavicle.",
      "Sports-related collisions or accidents where direct trauma is applied at right angles to the long axis of vulnerable bones."
    ],
    "risk_factors": [
      "Contact sports participation without proper protective equipment",
      "Occupations with falling hazards or impact risks",
      "Decreased bone density from any cause",
      "Previous fractures in the same anatomical region",
      "Poor nutrition affecting bone strength"
    ],
    "treatment": [
      "Standard immobilization using casts or functional braces for 6-8 weeks to maintain anatomical reduction and allow callus formation across the transverse fracture line.",
      "Possible surgical intervention if initial displacement exists or secondary displacement occurs during healing, particularly for weight-bearing bones.",
      "Analgesic medication management focusing on anti-inflammatory medications to control pain and swelling during the initial healing phase.",
      "Serial radiographic evaluation typically at 1, 2, 4, and 6 weeks to assess maintenance of reduction and progressive healing evidence.",
      "Progressive rehabilitation program following cast removal to address joint stiffness, muscle atrophy, and functional restoration."
    ],
    "prevention": [
      "Proper use of protective equipment including wrist guards during skating or boarding sports, shin guards in soccer, and padding in contact sports.",
      "Education regarding proper falling techniques to dissipate impact forces and avoid direct bone loading during accidental falls.",
      "Maintenance of bone strength through lifelong adequate nutrition, weight-bearing exercise, and avoidance of bone-toxic substances.",
      "Risk awareness and avoidance of high-impact activities without appropriate conditioning, technique, and protective equipment."
    ],
    "severity": "Moderate",
    "healing_time": "6-8 weeks"
  },


  "Transverse Displaced": {
    "description": "A transverse displaced fracture represents a severe injury where the bone breaks straight across with significant separation or overriding of the fracture fragments. This injury pattern combines the mechanical challenges of transverse fractures with the complexity of displacement, often resulting from higher energy trauma than simple transverse fractures. The displacement indicates complete disruption of the periosteal sleeve and usually requires surgical intervention to achieve anatomical reduction and stable fixation.",
    "symptoms": [
      "Immediate, severe pain at the fracture site that is constant and dramatically intensified by any movement or attempted function of the affected limb.",
      "Obvious visible deformity with palpable gap or step-off at the fracture site, often accompanied by visible shortening or angulation of the extremity.",
      "Complete loss of functional ability with inability to perform even minimal weight-bearing or movement due to both pain and mechanical instability.",
      "Rapidly developing significant swelling and extensive bruising that extends well beyond the immediate fracture area due to substantial soft tissue injury.",
      "Potential neurovascular compromise symptoms including numbness, pallor, paralysis, or pulselessness if displaced fragments injure adjacent structures."
    ],
    "causes": [
      "High-energy direct perpendicular impact from motor vehicle accidents, falls from height, or direct blows from heavy objects.",
      "Severe bending forces applied to limbs that exceed both the bone's strength and the soft tissue restraints' ability to maintain alignment.",
      "Crush mechanisms or significant trauma that delivers massive energy directly to specific bone locations, overwhelming all stabilizing structures."
    ],
    "risk_factors": [
      "Non-use of protective equipment during high-risk activities",
      "Osteoporosis or metabolic bone disease severe enough to allow displacement with minimal trauma",
      "Multiple trauma situations where attention is diverted from limb protection",
      "Extremes of age with associated bone fragility or high activity levels",
      "Alcohol or substance use impairing coordination and judgment"
    ],
    "treatment": [
      "Urgent surgical reduction and internal fixation to anatomically realign the bone fragments and create stable mechanical environment for healing.",
      "Rigid internal fixation typically using compression plates, intramedullary nails, or specialized devices designed to resist bending forces across the transverse fracture.",
      "Prolonged protected immobilization and restricted weight-bearing for 8-12 weeks minimum to prevent fixation failure and allow solid union formation.",
      "Extended recovery period typically lasting 3-6 months with close monitoring for complications including nonunion, malunion, or hardware-related issues.",
      "Comprehensive pain management, wound care, and rehabilitation supervision throughout the extended recovery process."
    ],
    "prevention": [
      "Consistent use of situation-appropriate protective equipment including helmets, body armor, or extremity protection during high-risk activities.",
      "Adherence to safety practices including defensive driving, workplace safety protocols, and environmental hazard awareness.",
      "Proactive home safety modifications including clutter removal, adequate lighting, and non-slip surfaces to prevent high-energy falls.",
      "Strict compliance with safety guidelines and regulations in sports, recreational activities, and occupational settings with injury potential."
    ],
    "severity": "High",
    "healing_time": "3-6 months"
  }
}
@app.get("/")
async def root():
    return {"message": "Bone Fracture Detection API", "status": "active"}


@app.get("/fracture-info/{fracture_type}")
async def get_fracture_info(fracture_type: str):
    """Get detailed information about a specific fracture type"""
    if fracture_type in FRACTURE_INFO:
        return FRACTURE_INFO[fracture_type]
    else:
        raise HTTPException(status_code=404, detail="Fracture type not found")


@app.get("/all-fracture-types")
async def get_all_fracture_types():
    """Get list of all fracture types"""
    return {"fracture_types": list(FRACTURE_INFO.keys())}


@app.post("/predict")
async def predict_fracture(file: UploadFile = File(...)):
    """Predict bone fracture from uploaded X-ray image"""
    try:
        # Read image file
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
       
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
       
        # Resize image
        img_resized = cv2.resize(img, (640, 640))
       
        # Run prediction
        results = model.predict(source=img_resized, imgsz=640, conf=0.5)
       
        # Get annotated image
        annotated = results[0].plot(line_width=2)
       
        # Convert to base64 for frontend display
        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
       
        # Extract predictions
        predictions = []
        boxes = results[0].boxes
       
        if len(boxes) > 0:
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
               
                predictions.append({
                    "class": class_name,
                    "confidence": round(confidence * 100, 2),
                    "info": FRACTURE_INFO.get(class_name, {})
                })
        else:
            predictions.append({
                "class": "No Fracture Detected",
                "confidence": 100.0,
                "info": {
                    "description": "No bone fracture detected in the image",
                    "recommendation": "If you're experiencing pain, consult a healthcare professional"
                }
            })


        return {
            "success": True,
            "predictions": predictions,
            "annotated_image": f"data:image/jpeg;base64,{img_base64}",
         
        }
           
       
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")




@app.post("/generate-pdf")
async def generate_pdf(data: dict):
    try:
        patient = data.get("patient", {})

        annotated_image_b64 = data.get("annotated_image")
        prediction = data.get("prediction")

        fracture_class = prediction.get("class", "Unknown")
        info = prediction.get("info", {})
        confidence = prediction.get("confidence", 0)

        # Decode image
        image_data = base64.b64decode(annotated_image_b64.split(",")[-1])
        image_stream = BytesIO(image_data)

        # Create PDF
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )

        styles = getSampleStyleSheet()
        styles['Normal'].fontName = 'OdiaFont'
        styles['Heading2'].fontName = 'OdiaFont'
        styles['Heading3'].fontName = 'OdiaFont'
        styles['Title'].fontName = 'OdiaFont'
        elements = []

        # Title
        elements.append(Paragraph("<b>Bone Fracture Detection Report (ହାଡ଼ଭଙ୍ଗା ଚିହ୍ନଟ ରିପୋର୍ଟ)</b>", styles['Title']))
        elements.append(Spacer(1, 12))

        patient = data.get("patient", {})

        elements.append(Paragraph("<b>Patient Details (ରୋଗୀଙ୍କ ବିବରଣୀ) : </b>", styles['Heading2']))
        elements.append(Spacer(1, 5))

        data = [
            [
                Paragraph(f"<b>Name (ନାମ):</b> {patient.get('name','')}", styles['Normal']),
                Paragraph(f"<b>Age (ବୟସ):</b> {patient.get('age','')}", styles['Normal'])
            ],
            [
                Paragraph(f"<b>Sex (ଲିଙ୍ଗ):</b> {patient.get('sex','')}", styles['Normal']),
                Paragraph(f"<b>Village (ଗ୍ରାମ):</b> {patient.get('village','')}", styles['Normal'])
            ]
        ]

        table = Table(data, colWidths=[250, 250])

        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ]))

        elements.append(table)

        elements.append(Spacer(1, 8))

        # ✅ RED LINE HERE
        elements.append(Spacer(1, 8))
        elements.append(HRFlowable(
            width="100%",
            thickness=1,        
            color=colors.black    
        ))
        elements.append(HRFlowable(
            width="100%",
            thickness=2,        # bold line
            color=colors.red    # red color
        ))
        elements.append(Spacer(1, 5))
        elements.append(HRFlowable(
            width="100%",
            thickness=1,        
            color=colors.black    
        ))
        elements.append(Spacer(1, 15))

        # Image
        img = RLImage(image_stream)
        img._restrictSize(5*inch, 3*inch)
        elements.append(img)
        elements.append(Spacer(1, 12))

        # Prediction
        elements.append(Paragraph(f"<b>Prediction:</b> {fracture_class}", styles['Heading2']))
        elements.append(Paragraph(f"<b>Confidence:</b> {confidence}%", styles['Normal']))
        elements.append(Spacer(1, 12))

        # Info Sections
        for key, val in info.items():
            # ✅ When "causes" comes → go to new page
            if key.lower() == "causes":
                elements.append(PageBreak())
            elements.append(Paragraph(f"<b>{key.capitalize()}</b>", styles['Heading3']))
            elements.append(Spacer(1, 6))

            if isinstance(val, list):
                bullet_list = ListFlowable(
                    [Paragraph(item, styles['Normal']) for item in val],
                    bulletType='bullet'
                )
                elements.append(bullet_list)
            else:
                elements.append(Paragraph(str(val), styles['Normal']))

            elements.append(Spacer(1, 12))

        # Footer
        elements.append(Spacer(1, 20))
        elements.append(Paragraph(
            "<i>Generated by Bone Fracture Detection System</i>",
            styles['Normal']
        ))

        doc.build(elements)
        buffer.seek(0)

        return Response(
            buffer.getvalue(),
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename={fracture_class}_Report.pdf"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)