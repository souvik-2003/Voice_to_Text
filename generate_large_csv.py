import csv
import random

def generate():
    data = [
        ["audio_filename", "language", "duration_sec", "original_transcript", "cleaned_transcript", "confidence_score"]
    ]

    sentences = [
        ("The server is down and we need to fix it", "The server is down and we need to fix it.", "en"),
        ("I will drop you at the aeroport", "I will drop you at the airport.", "en"),
        ("uhh the quick brown fox jumps over the uh lazy dog", "The quick brown fox jumps over the lazy dog.", "en"),
        ("so basically we r trying to optimize the model", "So basically, we are trying to optimize the model.", "en"),
        ("don't forget to bye milk and eggs from the store", "Don't forget to buy milk and eggs from the store.", "en"),
        ("यह बहुत सुन्दर है", "यह बहुत सुंदर है", "hi"),
        ("मुम्बई के बाजार मे काफी भीड है", "मुंबई के बाजार में काफी भीड़ है", "hi"),
        ("दिल्लि मे आज मोसम अच्छा है", "दिल्ली में आज मौसम अच्छा है", "hi"),
        ("नमस्कार मेरा नाम राहुल है", "नमस्ते मेरा नाम राहुल है", "hi"),
        ("ମୋତେ ଟିକେ ପାଣି ଦିଅନ୍ତୁ", "ମୋତେ ଟିକେ ପାଣି ଦିଅନ୍ତୁ", "or"),
        ("ମୁଁ ଭୁବନେଶ୍ୱର ଯାଉଛି", "ମୁଁ ଭୁବନେଶ୍ୱର ଯାଉଛି", "or"),
        ("तुम्ही कसे आहात?", "तुम्ही कसे आहात?", "mr"),
        ("मी मुम्बई ला जात आहे", "मी मुंबई ला जात आहे", "mr"),
        ("माझे महाविद्यालय पुण्यात आहे", "माझे महाविद्यालय पुणे येथे आहे", "mr"),
        ("ನನಗೆ ಸ್ವಲ್ಪ ಸಮಯ ಕೊಡಿ", "ನನಗೆ ಸ್ವಲ್ಪ ಸಮಯ ಕೊಡಿ", "kn"),
        ("ಆಸ್ಪತ್ರ ಎಲ್ಲಿದೆ?", "ಆಸ್ಪತ್ರೆ ಎಲ್ಲಿದೆ?", "kn"),
        ("ನಮಸ್ಕಾರ ನಾನು ಬೆಂಗಲೂರು ನಿಂದ ಬಂದಿದ್ದೇನೆ", "ನಮಸ್ಕಾರ ನಾನು ಬೆಂಗಳೂರು ನಿಂದ ಬಂದಿದ್ದೇನೆ", "kn"),
        ("இது மிகவும் கடினமாக உள்ளது", "இது மிகவும் கடினமாக உள்ளது", "ta"),
        ("வணக்கம நான் சென்னை செல்கிறேன்", "வணக்கம் நான் சென்னை செல்கிறேன்", "ta"),
        ("பெங்கலூரு மிகவும் அழகானது", "பெங்களூரு மிகவும் அழகானது", "ta"),
        ("నేను రేపు వస్తాను", "నేను రేపు వస్తాను", "te"),
        ("హైద్రాబాద్ లో ట్రాఫిక్ ఎక్కువ", "హైదరాబాద్ లో ట్రాఫిక్ ఎక్కువ", "te"),
        ("బెంగుళూరు చాలా చల్లగా ఉంది", "బెంగళూరు చాలా చల్లగా ఉంది", "te"),
        ("আকাষ খুব পরিষ্কার", "আকাশ খুব পরিষ্কার", "bn"),
        ("কলকতা তে আজ বৃষ্টি হচ্চে", "কলকাতা তে আজ বৃষ্টি হচ্ছে", "bn"),
        ("নমস্কার আমি ভারত থেকে আসচি", "নমস্কার আমি ভারত থেকে আসছি", "bn"),
        ("ਮੈਨੂੰ ਨਹੀਂ ਪਤਾ", "ਮੈਨੂੰ ਨਹੀਂ ਪਤਾ", "pa"),
        ("ਚੰਡੀਗੜ ਦੀਆਂ ਸੜਕਾਂ ਸਾਫ਼ ਹਨ", "ਚੰਡੀਗੜ੍ਹ ਦੀਆਂ ਸੜਕਾਂ ਸਾਫ਼ ਹਨ", "pa"),
        ("ਮੈਂ ਅੰਮ੍ਰਿੱਤਸਰ ਜਾ ਰਿਹਾ ਹਾਂ", "ਮੈਂ ਅੰਮ੍ਰਿਤਸਰ ਜਾ ਰਿਹਾ ਹਾਂ", "pa"),
        ("અમ્દાવાદ ખુબ મોટું શહેર છે", "અમદાવાદ ખુબ મોટું શહેર છે", "gu"),
        ("സ്കൂൾ എവിടെയാണ്?", "സ്കൂൾ എവിടെയാണ്?", "ml"),
        ("মই গুৱাহটী যাম", "মই গুৱাহাটী যাম", "as"),
        ("म काठमाण्डौ बाट आएको हुँ", "म काठमाडौं बाट आएको हुँ", "ne")
    ]
    
    for i in range(1000):
        s = random.choice(sentences)
        ext = random.choice([".wav", ".mp3", ".m4a"])
        duration = round(random.uniform(5.0, 180.0), 1)
        conf = round(random.uniform(0.65, 0.99), 2)
        data.append([f"voice_sample_{i+1:04d}{ext}", s[2], duration, s[0], s[1], conf])

    with open("sample_data.csv", mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerows(data)
    print("Created massive sample_data.csv with exactly 1000 records.")

if __name__ == '__main__':
    generate()
