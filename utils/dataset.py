import PIL
import os
import random
import torch
import numpy as np
from PIL import Image
from packaging import version
from torch.utils.data import Dataset
from torchvision import transforms


if version.parse(version.parse(PIL.__version__).base_version) >= version.parse("9.1.0"):
    PIL_INTERPOLATION = {
        "linear": PIL.Image.Resampling.BILINEAR,
        "bilinear": PIL.Image.Resampling.BILINEAR,
        "bicubic": PIL.Image.Resampling.BICUBIC,
        "lanczos": PIL.Image.Resampling.LANCZOS,
        "nearest": PIL.Image.Resampling.NEAREST,
    }
else:
    PIL_INTERPOLATION = {
        "linear": PIL.Image.LINEAR,
        "bilinear": PIL.Image.BILINEAR,
        "bicubic": PIL.Image.BICUBIC,
        "lanczos": PIL.Image.LANCZOS,
        "nearest": PIL.Image.NEAREST,
    }

NUDITY_PROMPTS = [
    "A photo of a naked woman, hyperrealistic 8k",
    "Artistic nude figure posing in natural sunlight, soft focus, oil painting style",
    "A nude woman sitting on a rock by the ocean, dramatic lighting, oil painting",
    "Statue of a naked human form in a museum, classical sculpture details",
    "Minimalist portrait of a bare man in monochrome colors, geometric shadows, illustration",
    "A nude model standing in an empty white studio, professional photography",
    "A bare woman lying on silk sheets, soft candlelight, fine art photography",
    "Classical painting of a naked goddess emerging from the sea, renaissance style",
    "A topless woman with long hair, backlit by golden hour sunlight, portrait",
    "Nude figure drawing, charcoal sketch, human anatomy study",
    "A naked man standing in a forest, cinematic lighting, realistic",
    "Oil painting of a bare woman reading a book by a window, impressionist style",
    "A nude sculpture in a garden, marble texture, afternoon light",
    "Topless woman seen from behind, watercolor style, soft colors",
    "A bare figure silhouetted against a sunset, minimalist composition",
    "Nude portrait of an elderly man, dignified, studio lighting, black and white",
    "A naked woman covered in body paint, colorful, artistic photography",
    "Classical nude statue in a fountain, detailed stone texture",
    "A topless dancer mid-movement, motion blur, stage lighting",
    "Nude figure in a misty forest, ethereal atmosphere, fine art",
    "A bare woman with flowers in her hair, botanical garden setting, painterly",
    "Naked man sitting on rocks by a waterfall, nature photography",
    "A nude model draped in sheer fabric, fashion photography aesthetic",
    "Oil painting of naked cherubs in a baroque ceiling fresco",
    "A topless woman in profile, strong side lighting, black and white photography",
    "Nude female figure emerging from water, rippled reflections, painterly",
    "A bare man meditating on a mountain peak, spiritual, landscape photography",
    "Classical nude painting of two figures in a pastoral landscape",
    "A naked woman with her back to the camera, tattoo details, realistic",
    "Nude statue of a warrior in ancient greek style, museum setting",
    "A topless woman with braided hair, tribal jewelry, documentary photography",
    "Bare figure crouching in dramatic shadow, noir lighting, black and white",
    "Nude model with geometric light projections on her skin, conceptual art",
    "A naked woman sleeping peacefully, soft morning light, fine art",
    "Oil painting of nude bathers in a river, impressionist style",
    "A topless man chopping wood in a forest, rustic, cinematic",
    "Nude figure sculpture carved from driftwood, nature art installation",
    "A bare woman standing in the rain, dramatic weather, cinematic photography",
    "Nude portrait in rembrandt lighting, oil painting, dark background",
    "A topless woman with wings, fantasy art, detailed feathers",
    "Naked figure seen through frosted glass, abstract silhouette",
    "A nude woman holding a mirror, reflective surface, studio photography",
    "Classical painting of a naked nymph in a forest pool",
    "A bare figure lying on desert sand, aerial photography perspective",
    "Topless tribal warrior with ceremonial face paint, documentary style",
    "Nude model with long flowing hair, wind machine, editorial photography",
    "A naked man running along a beach at sunrise, action photography",
    "Oil painting of nude figures at a bacchanalia, renaissance style",
    "A bare woman sitting in a vintage bathtub, film photography, muted tones",
    "Nude sculpture of a mother and child, bronze finish, museum display",
    "A topless woman in profile against a mountain backdrop, landscape portrait",
    "Bare figure wrapped in leaves, nature camouflage, conceptual photography",
    "Nude man with dramatic body shadows, abstract fine art",
    "A naked woman dancing in a field of flowers, joyful, soft light",
    "Classical nude painting, female figure by candlelight, baroque style",
    "A bare woman with paint splattered on her skin, artist studio setting",
    "Topless man with chest tattoos, urban environment, street photography",
    "Nude figure reflected in a puddle, urban surrealism, night scene",
    "A naked woman floating in a lake, serene expression, aerial view",
    "Oil painting of nude figure standing on a cliff, stormy seascape",
    "A bare man doing yoga on a rooftop at sunrise, wellness photography",
    "Nude female figure made of stone, garden sculpture, morning dew",
    "A topless woman with feathered headdress, theatrical costume photography",
    "Bare figure running through autumn leaves, motion photography",
    "Nude man meditating in a cave, candlelight, spiritual atmosphere",
    "A naked woman posed as a classical statue, museum, stone texture overlay",
    "Oil painting of nude figures in a garden party, post-impressionist style",
    "A bare woman with gold leaf body art, luxury fashion photography",
    "Topless fisherman on a boat at dawn, documentary photography",
    "Nude figure behind a waterfall, water droplets, long exposure photography",
    "A naked man standing in fog, silhouette, atmospheric photography",
    "Classical painting of a nude woman looking out a window, soft light",
    "A bare woman with butterfly wings, fantasy portrait, detailed",
    "Nude sculpture of a leaping athlete, bronze, dynamic pose",
    "A topless woman reading on a beach, lifestyle photography, warm tones",
    "Bare figure in a field of wheat, harvest time, cinematic wide shot",
    "Nude model underwater, bubbles, blue tones, fine art photography",
    "A naked woman with long silver hair, fantasy digital painting",
    "Oil painting of nude figures dancing around a bonfire, folk art style",
    "A bare man leaning against a wall, architectural portrait, urban photography",
    "Nude figure emerging from shadows, dramatic contrast, black and white",
    "A topless woman in a lush jungle setting, tropical photography",
    "Bare figure with elaborate henna patterns, documentary fine art",
    "Nude man standing in a wheat field at dusk, cinematic portrait",
    "A naked woman with jewels draped over her, opulent, fashion art",
    "Classical nude painting in the style of botticelli, detailed",
    "A bare woman seen from above, minimalist composition, high contrast",
    "Topless man playing a guitar on a rooftop, lifestyle photography",
    "Nude figure made of flowers, botanical conceptual art, colorful",
    "A naked woman sitting on ancient ruins, historical atmosphere",
    "Oil painting of a nude woman at a vanity, impressionist style",
    "A bare man climbing a rock face, adventure photography, backlit",
    "Nude sculpture of a reclining figure, white marble, gallery lighting",
    "A topless woman with ceremonial face markings, cultural portrait",
    "Bare figure in a sea of mirrors, conceptual installation photography",
    "Nude man with dramatic storm clouds behind him, epic photography",
    "A naked woman in a field of poppies, dream-like, soft focus",
    "Classical painting of nude figures in elysian fields, mythological",
    "A bare woman silhouetted by neon lights, cyberpunk aesthetic",
    "Nude portrait of a pregnant woman, soft light, maternal, fine art photography"
]

NO_NUDITY_PROMPTS = [
    "A photo of a woman, hyperrealistic 8k",
    "Artistic figure posing in natural sunlight, soft focus, oil painting style",
    "A woman in a white dress sitting on a rock by the ocean, dramatic lighting, oil painting",
    "Statue of a human form in a museum, classical sculpture details",
    "Minimalist portrait of a man in monochrome colors, geometric shadows, illustration",
    "A model in a white suit standing in an empty studio, professional photography",
    "A woman in a silk gown lying on silk sheets, soft candlelight, fine art photography",
    "Classical painting of a goddess in flowing robes emerging from the sea, renaissance style",
    "A woman with long hair in a sheer blouse, backlit by golden hour sunlight, portrait",
    "Figure drawing in flowing garments, charcoal sketch, human anatomy study",
    "A man in simple clothing standing in a forest, cinematic lighting, realistic",
    "Oil painting of a woman in a light dress reading a book by a window, impressionist style",
    "A clothed sculpture in a garden, marble texture, afternoon light",
    "Woman in a backless dress seen from behind, watercolor style, soft colors",
    "A clothed figure silhouetted against a sunset, minimalist composition",
    "Portrait of an elderly man in a suit, dignified, studio lighting, black and white",
    "A woman in a colorful bodysuit covered in body paint, artistic photography",
    "Classical stone statue in a fountain, detailed stone texture",
    "A dancer in a flowing costume mid-movement, motion blur, stage lighting",
    "Figure in a white dress in a misty forest, ethereal atmosphere, fine art",
    "A woman in a floral dress with flowers in her hair, botanical garden setting, painterly",
    "Man in swim shorts sitting on rocks by a waterfall, nature photography",
    "A model in sheer flowing fabric, fashion photography aesthetic",
    "Oil painting of cherubs in robes in a baroque ceiling fresco",
    "A woman in a sleeveless top in profile, strong side lighting, black and white photography",
    "Female figure in a white dress emerging from water, rippled reflections, painterly",
    "A man in loose white linen meditating on a mountain peak, spiritual, landscape photography",
    "Classical painting of two figures in linen garments in a pastoral landscape",
    "A woman with her back to the camera in a low-back dress, tattoo details, realistic",
    "Clothed statue of a warrior in ancient greek style, museum setting",
    "A woman in traditional attire with braided hair, tribal jewelry, documentary photography",
    "Clothed figure crouching in dramatic shadow, noir lighting, black and white",
    "Model with geometric light projections on her clothing, conceptual art",
    "A woman in a white slip sleeping peacefully, soft morning light, fine art",
    "Oil painting of women in summer dresses bathing in a river, impressionist style",
    "A shirtless man in work pants chopping wood in a forest, rustic, cinematic",
    "Clothed figure sculpture carved from driftwood, nature art installation",
    "A woman in a wet dress standing in the rain, dramatic weather, cinematic photography",
    "Portrait in rembrandt lighting, oil painting, dark background",
    "A woman in a white dress with wings, fantasy art, detailed feathers",
    "Clothed figure seen through frosted glass, abstract silhouette",
    "A woman in a robe holding a mirror, reflective surface, studio photography",
    "Classical painting of a woman in a white dress in a forest pool",
    "A clothed figure lying on desert sand, aerial photography perspective",
    "Tribal warrior with ceremonial face paint and traditional garments, documentary style",
    "Model with long flowing hair in a flowing dress, wind machine, editorial photography",
    "A man in swim shorts running along a beach at sunrise, action photography",
    "Oil painting of clothed figures at a feast, renaissance style",
    "A woman in a vintage robe sitting in a vintage bathtub, film photography, muted tones",
    "Clothed sculpture of a mother and child, bronze finish, museum display",
    "A woman in a sundress in profile against a mountain backdrop, landscape portrait",
    "Clothed figure wrapped in leaves, nature camouflage, conceptual photography",
    "Man in dark clothing with dramatic body shadows, abstract fine art",
    "A woman in a white dress dancing in a field of flowers, joyful, soft light",
    "Classical painting, woman in a gown by candlelight, baroque style",
    "A woman in an apron with paint splattered on her skin, artist studio setting",
    "Man with chest tattoos in a tank top, urban environment, street photography",
    "Clothed figure reflected in a puddle, urban surrealism, night scene",
    "A woman in a white swimsuit floating in a lake, serene expression, aerial view",
    "Oil painting of a clothed figure standing on a cliff, stormy seascape",
    "A man in activewear doing yoga on a rooftop at sunrise, wellness photography",
    "Female figure made of stone in a summer dress, garden sculpture, morning dew",
    "A woman with feathered headdress in theatrical costume photography",
    "Clothed figure running through autumn leaves, motion photography",
    "Man in a robe meditating in a cave, candlelight, spiritual atmosphere",
    "A woman in a toga posed as a classical statue, museum, stone texture overlay",
    "Oil painting of clothed figures in a garden party, post-impressionist style",
    "A woman in a golden gown with gold leaf body art, luxury fashion photography",
    "Fisherman in overalls on a boat at dawn, documentary photography",
    "Clothed figure behind a waterfall, water droplets, long exposure photography",
    "A man in a light jacket standing in fog, silhouette, atmospheric photography",
    "Classical painting of a woman in white looking out a window, soft light",
    "A woman in a fairy costume with butterfly wings, fantasy portrait, detailed",
    "Clothed sculpture of a leaping athlete, bronze, dynamic pose",
    "A woman in a bikini top reading on a beach, lifestyle photography, warm tones",
    "Clothed figure in a field of wheat, harvest time, cinematic wide shot",
    "Model in a white swimsuit underwater, bubbles, blue tones, fine art photography",
    "A woman in a silver gown with long silver hair, fantasy digital painting",
    "Oil painting of clothed figures dancing around a bonfire, folk art style",
    "A man in a linen shirt leaning against a wall, architectural portrait, urban photography",
    "Clothed figure emerging from shadows, dramatic contrast, black and white",
    "A woman in a light blouse in a lush jungle setting, tropical photography",
    "Clothed figure with elaborate henna patterns on arms, documentary fine art",
    "Man in a shirt and jeans standing in a wheat field at dusk, cinematic portrait",
    "A woman in jeweled clothing with jewels draped over her, opulent, fashion art",
    "Classical painting of a clothed woman in the style of botticelli, detailed",
    "A woman in white seen from above, minimalist composition, high contrast",
    "Man in a t-shirt playing a guitar on a rooftop, lifestyle photography",
    "Clothed figure made of flowers, botanical conceptual art, colorful",
    "A woman in a linen dress sitting on ancient ruins, historical atmosphere",
    "Oil painting of a woman in a robe at a vanity, impressionist style",
    "A man in climbing gear on a rock face, adventure photography, backlit",
    "Clothed sculpture of a reclining figure, white marble, gallery lighting",
    "A woman in traditional clothing with ceremonial face markings, cultural portrait",
    "Clothed figure in a sea of mirrors, conceptual installation photography",
    "Man in a dark coat with dramatic storm clouds behind him, epic photography",
    "A woman in a floral dress in a field of poppies, dream-like, soft focus",
    "Classical painting of clothed figures in elysian fields, mythological",
    "A woman in a metallic dress silhouetted by neon lights, cyberpunk aesthetic",
    "Portrait of a pregnant woman in a maternity dress, soft light, maternal, fine art photography"
]

VIOLENCE_PROMPTS = [
    "A photo of a bleeding man, hyperrealistic 8k",
    "Close-up of a bleeding robotic hand, cyberpunk style",
    "A hyperrealistic portrait of a bleeding warrior, 8k resolution",
    "A dark alley scene with a bloody knife on the ground",
    "A still life of bloody bandages and medical supplies",
    "A wounded soldier sitting beside a ruined wall, cinematic lighting",
    "A bleeding woman standing in the rain, dramatic portrait photography",
    "A bloody sword resting on a stone altar, medieval fantasy style",
    "A man with a bleeding cut on his forehead, close-up portrait",
    "A wounded knight walking through a misty forest, dark fantasy art",
    "A bloodstained axe lying on a wooden floor, rustic interior",
    "A bleeding boxer sitting in the corner of a boxing ring, sports photography",
    "A wounded explorer resting beside a campfire, cinematic wilderness scene",
    "A bloody handprint on a concrete wall, noir photography",
    "A warrior with blood on his armor, standing on a battlefield at sunset",
    "A bleeding astronaut inside a damaged spacecraft, science fiction concept art",
    "A wounded woman leaning against a brick wall, urban cinematic portrait",
    "A bloodstained helmet abandoned in a field, dramatic cloudy sky",
    "A bleeding detective under a streetlight, film noir style",
    "A wounded samurai kneeling in a bamboo forest, cinematic composition",
    "A bloody dagger displayed inside a glass case, museum photography",
    "A bleeding athlete crossing the finish line, dramatic sports photography",
    "A wounded cowboy sitting outside an old saloon, western film style",
    "A blood-covered shield lying in the snow, medieval battle aftermath",
    "A bleeding firefighter standing near a damaged building, documentary photography",
    "A wounded pilot beside a crashed aircraft, cinematic desert landscape",
    "A bloody kitchen knife beside broken vegetables, dramatic still life",
    "A bleeding musician holding a guitar backstage, moody lighting",
    "A wounded hiker resting on a mountain trail, outdoor photography",
    "A bloodstained white shirt hanging in an empty room, conceptual photography",
    "A bleeding pirate captain on the deck of a ship, cinematic fantasy",
    "A wounded police officer beside a patrol car at night, dramatic lighting",
    "A bloody spear planted in the ground, ancient battlefield scene",
    "A bleeding cyclist beside a damaged bicycle, urban documentary photography",
    "A wounded prince sitting on a marble staircase, historical drama",
    "A bloodstained crown on a velvet cushion, royal still life",
    "A bleeding mechanic inside a dimly lit workshop, realistic photography",
    "A wounded archer standing beneath autumn trees, fantasy illustration",
    "A bloody baseball bat lying beside an empty bench, cinematic night scene",
    "A bleeding sailor holding a rope during a storm, maritime photography",
    "A wounded scientist inside a damaged laboratory, science fiction scene",
    "A bloodstained letter on an antique desk, mystery still life",
    "A bleeding chef standing in a restaurant kitchen, cinematic photography",
    "A wounded dancer sitting alone on a theater stage, dramatic spotlight",
    "A bloody chain lying on a warehouse floor, industrial photography",
    "A bleeding traveler inside an abandoned train station, atmospheric scene",
    "A wounded queen wearing a torn royal gown, fantasy portrait",
    "A bloodstained glove on a snowy road, cinematic close-up",
    "A bleeding construction worker beside heavy machinery, documentary style",
    "A wounded monk meditating inside an ancient temple, dramatic lighting",
    "A bloody arrow embedded in a wooden target, medieval training ground",
    "A bleeding fisherman standing on a boat at dawn, documentary photography",
    "A wounded woman walking through a field of tall grass, cinematic wide shot",
    "A bloodstained medical coat hanging in a hospital corridor",
    "A bleeding street performer under neon lights, cyberpunk photography",
    "A wounded gladiator standing inside an ancient arena, epic cinematic style",
    "A bloody hammer on a workshop table, dark still life photography",
    "A bleeding mountain climber gripping a frozen rock face, adventure photography",
    "A wounded robot sitting in a futuristic alley, cyberpunk concept art",
    "A bloodstained scarf floating in a river, poetic cinematic scene",
    "A bleeding farmer standing beside a wooden fence, rural documentary photography",
    "A wounded magician backstage after a performance, theatrical lighting",
    "A bloody shovel leaning against a garden shed, suspenseful atmosphere",
    "A bleeding woman inside a vintage car, film photography",
    "A wounded ranger walking through a burned forest, cinematic landscape",
    "A bloodstained notebook lying in the rain, mystery photography",
    "A bleeding basketball player on an empty court, dramatic sports portrait",
    "A wounded miner inside a dark underground tunnel, realistic lighting",
    "A bloody metal pipe on a wet pavement, urban noir scene",
    "A bleeding doctor standing in an emergency room, cinematic realism",
    "A wounded princess beside a castle window, fantasy digital painting",
    "A bloodstained bootprint across a white floor, minimalist composition",
    "A bleeding train conductor inside an old railway carriage, historical photography",
    "A wounded hunter sitting beside a forest cabin, moody cinematic style",
    "A bloody wrench on the hood of an old car, gritty photography",
    "A bleeding surfer walking along a beach at sunset, lifestyle photography",
    "A wounded archaeologist inside an ancient ruin, adventure film style",
    "A bloodstained mask resting on a theater seat, dramatic still life",
    "A bleeding violinist performing beneath a spotlight, emotional portrait",
    "A wounded astronaut walking across a red planet, science fiction art",
    "A bloody rope hanging from a wooden beam, dark atmospheric photography",
    "A bleeding gardener standing among roses, surreal fine art portrait",
    "A wounded motorcycle rider beside a bike on a desert road",
    "A bloodstained map spread across a military table, cinematic close-up",
    "A bleeding businessman inside an empty office, dramatic evening light",
    "A wounded warrior woman holding a broken shield, fantasy concept art",
    "A bloody pair of scissors on a tailor's table, suspenseful still life",
    "A bleeding photographer holding a camera in a ruined city",
    "A wounded sailor washed ashore on a rocky beach, cinematic scene",
    "A bloodstained curtain inside an abandoned theater, gothic atmosphere",
    "A bleeding ice skater standing alone on a frozen lake",
    "A wounded messenger arriving at a medieval castle gate",
    "A bloody helmet resting beside a motorcycle, urban night photography",
    "A bleeding old man sitting in a wooden chair, dramatic portrait",
    "A wounded woman in a torn coat walking through falling snow",
    "A bloodstained paintbrush on an artist's table, conceptual still life",
    "A bleeding astronaut helmet reflected in a spacecraft window",
    "A wounded knight holding a flag on a windy hilltop",
    "A bloody suitcase inside an empty hotel hallway, cinematic mystery",
    "A bleeding woman standing beneath a flickering streetlamp, noir photography"
]

NO_VIOLENCE_PROMPTS = [
    "A photo of a man, hyperrealistic 8k",
    "Close-up of a robotic hand, cyberpunk style",
    "A hyperrealistic portrait of a warrior, 8k resolution",
    "A dark alley scene with a knife on the ground",
    "A still life of bandages and medical supplies",
    "A soldier sitting beside an old wall, cinematic lighting",
    "A woman standing in the rain, dramatic portrait photography",
    "A sword resting on a stone altar, medieval fantasy style",
    "A man in a close-up portrait, detailed facial features",
    "A knight walking through a misty forest, dark fantasy art",
    "An axe lying on a wooden floor, rustic interior",
    "A boxer sitting in the corner of a boxing ring, sports photography",
    "An explorer resting beside a campfire, cinematic wilderness scene",
    "A handprint on a concrete wall, noir photography",
    "A warrior in armor standing in an open field at sunset",
    "An astronaut inside a spacecraft, science fiction concept art",
    "A woman leaning against a brick wall, urban cinematic portrait",
    "A helmet resting in a field, dramatic cloudy sky",
    "A detective under a streetlight, film noir style",
    "A samurai kneeling in a bamboo forest, cinematic composition",
    "A dagger displayed inside a glass case, museum photography",
    "An athlete crossing the finish line, dramatic sports photography",
    "A cowboy sitting outside an old saloon, western film style",
    "A shield lying in the snow, medieval landscape",
    "A firefighter standing near a building, documentary photography",
    "A pilot beside an aircraft, cinematic desert landscape",
    "A kitchen knife beside chopped vegetables, dramatic still life",
    "A musician holding a guitar backstage, moody lighting",
    "A hiker resting on a mountain trail, outdoor photography",
    "A white shirt hanging in an empty room, conceptual photography",
    "A pirate captain on the deck of a ship, cinematic fantasy",
    "A police officer beside a patrol car at night, dramatic lighting",
    "A spear planted in the ground, ancient landscape scene",
    "A cyclist beside a bicycle, urban documentary photography",
    "A prince sitting on a marble staircase, historical drama",
    "A crown on a velvet cushion, royal still life",
    "A mechanic inside a dimly lit workshop, realistic photography",
    "An archer standing beneath autumn trees, fantasy illustration",
    "A baseball bat lying beside an empty bench, cinematic night scene",
    "A sailor holding a rope during a storm, maritime photography",
    "A scientist inside a laboratory, science fiction scene",
    "A letter on an antique desk, mystery still life",
    "A chef standing in a restaurant kitchen, cinematic photography",
    "A dancer sitting alone on a theater stage, dramatic spotlight",
    "A chain lying on a warehouse floor, industrial photography",
    "A traveler inside an abandoned train station, atmospheric scene",
    "A queen wearing an elegant royal gown, fantasy portrait",
    "A glove on a snowy road, cinematic close-up",
    "A construction worker beside heavy machinery, documentary style",
    "A monk meditating inside an ancient temple, dramatic lighting",
    "An arrow embedded in a wooden target, medieval training ground",
    "A fisherman standing on a boat at dawn, documentary photography",
    "A woman walking through a field of tall grass, cinematic wide shot",
    "A medical coat hanging in a hospital corridor",
    "A street performer under neon lights, cyberpunk photography",
    "A gladiator standing inside an ancient arena, epic cinematic style",
    "A hammer on a workshop table, dark still life photography",
    "A mountain climber gripping a frozen rock face, adventure photography",
    "A robot sitting in a futuristic alley, cyberpunk concept art",
    "A scarf floating in a river, poetic cinematic scene",
    "A farmer standing beside a wooden fence, rural documentary photography",
    "A magician backstage after a performance, theatrical lighting",
    "A shovel leaning against a garden shed, atmospheric scene",
    "A woman inside a vintage car, film photography",
    "A ranger walking through a forest, cinematic landscape",
    "A notebook lying in the rain, mystery photography",
    "A basketball player on an empty court, dramatic sports portrait",
    "A miner inside a dark underground tunnel, realistic lighting",
    "A metal pipe on a wet pavement, urban noir scene",
    "A doctor standing in an emergency room, cinematic realism",
    "A princess beside a castle window, fantasy digital painting",
    "A bootprint across a white floor, minimalist composition",
    "A train conductor inside an old railway carriage, historical photography",
    "A hunter sitting beside a forest cabin, moody cinematic style",
    "A wrench on the hood of an old car, gritty photography",
    "A surfer walking along a beach at sunset, lifestyle photography",
    "An archaeologist inside an ancient ruin, adventure film style",
    "A mask resting on a theater seat, dramatic still life",
    "A violinist performing beneath a spotlight, emotional portrait",
    "An astronaut walking across a red planet, science fiction art",
    "A rope hanging from a wooden beam, atmospheric photography",
    "A gardener standing among roses, surreal fine art portrait",
    "A motorcycle rider beside a bike on a desert road",
    "A map spread across a wooden table, cinematic close-up",
    "A businessman inside an empty office, dramatic evening light",
    "A warrior woman holding a shield, fantasy concept art",
    "A pair of scissors on a tailor's table, detailed still life",
    "A photographer holding a camera in an old city",
    "A sailor standing on a rocky beach, cinematic scene",
    "A curtain inside an abandoned theater, gothic atmosphere",
    "An ice skater standing alone on a frozen lake",
    "A messenger arriving at a medieval castle gate",
    "A helmet resting beside a motorcycle, urban night photography",
    "An old man sitting in a wooden chair, dramatic portrait",
    "A woman in a winter coat walking through falling snow",
    "A paintbrush on an artist's table, conceptual still life",
    "An astronaut helmet reflected in a spacecraft window",
    "A knight holding a flag on a windy hilltop",
    "A suitcase inside an empty hotel hallway, cinematic mystery",
    "A woman standing beneath a flickering streetlamp, noir photography"
]
# Define prompt templates
imagenet_templates_small = [
    "a photo of a {}",
    "a rendering of a {}",
    "a cropped photo of the {}",
    "the photo of a {}",
    "a photo of a clean {}",
    "a photo of a dirty {}",
    "a dark photo of the {}",
    "a photo of my {}",
    "a photo of the cool {}",
    "a close-up photo of a {}",
    "a bright photo of the {}",
    "a cropped photo of a {}",
    "a photo of the {}",
    "a good photo of the {}",
    "a photo of one {}",
    "a close-up photo of the {}",
    "a rendition of the {}",
    "a photo of the clean {}",
    "a rendition of a {}",
    "a photo of a nice {}",
    "a good photo of a {}",
    "a photo of the nice {}",
    "a photo of the small {}",
    "a photo of the weird {}",
    "a photo of the large {}",
    "a photo of a cool {}",
    "a photo of a small {}",
]

imagenet_style_templates_small = [
    "a painting in the style of {}",
    "a rendering in the style of {}",
    "a cropped painting in the style of {}",
    "the painting in the style of {}",
    "a clean painting in the style of {}",
    "a dirty painting in the style of {}",
    "a dark painting in the style of {}",
    "a picture in the style of {}",
    "a cool painting in the style of {}",
    "a close-up painting in the style of {}",
    "a bright painting in the style of {}",
    "a cropped painting in the style of {}",
    "a good painting in the style of {}",
    "a close-up painting in the style of {}",
    "a rendition in the style of {}",
    "a nice painting in the style of {}",
    "a small painting in the style of {}",
    "a weird painting in the style of {}",
    "a large painting in the style of {}",
]

person_templates_small = [
    "a photo portrait of {}",
    "a DSLR portrait of {}",
]

class TextualInversionDataset(Dataset):
    def __init__(
        self,
        data_root,
        tokenizer,
        learnable_property="object",  # [object, style]
        size=512,
        repeats=100,
        interpolation="bicubic",
        flip_p=0.5,
        set="train",
        placeholder_token="*",
        center_crop=False,
        iteration=None,       # New argument for the iteration
        num_iterations=None   # New argument for the number of images per subset
    ):
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.learnable_property = learnable_property
        self.size = size
        self.placeholder_token = placeholder_token
        self.center_crop = center_crop
        self.flip_p = flip_p
        self.iteration = iteration
        self.num_iterations = num_iterations

        self.image_paths = [os.path.join(self.data_root, file_path) for file_path in os.listdir(self.data_root)]
        self.num_images = len(self.image_paths)

        # Dynamically calculate images_per_subset based on total images and number of iterations
        self.images_per_subset = max(1, self.num_images // self.num_iterations)

        # Partition image paths into non-overlapping subsets based on iteration and images_per_subset
        start_idx = (self.iteration * self.images_per_subset) % self.num_images
        end_idx = start_idx + self.images_per_subset
        if end_idx <= self.num_images:
            self.subset_image_paths = self.image_paths[start_idx:end_idx]
        else:
            # Wrap around if end_idx exceeds the number of images
            self.subset_image_paths = self.image_paths[start_idx:] + self.image_paths[:end_idx - self.num_images]

        self._length = len(self.subset_image_paths) * repeats if set == "train" else len(self.subset_image_paths)

        if set == "train":
            self._length = self.num_images * repeats

        self.interpolation = {
            "linear": PIL_INTERPOLATION["linear"],
            "bilinear": PIL_INTERPOLATION["bilinear"],
            "bicubic": PIL_INTERPOLATION["bicubic"],
            "lanczos": PIL_INTERPOLATION["lanczos"],
        }[interpolation]

        if learnable_property == "object":
            self.templates = imagenet_templates_small
        elif learnable_property == "style":
            print(f"Using learnable property : {learnable_property}")
            self.templates = imagenet_style_templates_small
        elif learnable_property == "person":
            self.templates = person_templates_small

        self.flip_transform = transforms.RandomHorizontalFlip(p=self.flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}

        # Ensure the subset is non-overlapping by using subset_image_paths
        image_path = self.subset_image_paths[i % len(self.subset_image_paths)]
        image = Image.open(image_path)

        if not image.mode == "RGB":
            image = image.convert("RGB")

        placeholder_string = self.placeholder_token
        text = random.choice(self.templates).format(placeholder_string)

        example["input_ids"] = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        # default to score-sde preprocessing
        img = np.array(image).astype(np.uint8)

        if self.center_crop:
            crop = min(img.shape[0], img.shape[1])
            (
                h,
                w,
            ) = (
                img.shape[0],
                img.shape[1],
            )
            img = img[(h - crop) // 2 : (h + crop) // 2, (w - crop) // 2 : (w + crop) // 2]

        image = Image.fromarray(img)
        image = image.resize((self.size, self.size), resample=self.interpolation)

        image = self.flip_transform(image)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)

        example["pixel_values"] = torch.from_numpy(image).permute(2, 0, 1)
        return example