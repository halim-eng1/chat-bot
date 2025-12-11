import json
import pickle
import numpy as np
import customtkinter as ctk
from keras.models import load_model
import random

# Load the trained model and artifacts
print("Loading model and artifacts...")
model = load_model('chat_model.h5')
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
with open('encoder.pkl', 'rb') as f:
    encoder = pickle.load(f)
with open('intents.json', 'r', encoding='utf-8') as f:
    intents_data = json.load(f)

print("Model loaded successfully!")

# State Machine Variables
order_state = None
order_data = {}

import re 

def get_response(user_input):
    global order_state, order_data
    
    # --- State Machine: Order Process ---
    
    if order_state == "waiting_for_name":
        order_data['name'] = user_input.strip()
        order_state = "waiting_for_product"
        return "أهلاً بك يا " + order_data['name'] + "،\nما هو المنتج؟ (هودي - جاكت - بنطلون)\n(يمكنك تحديد الكمية، مثلاً: 2 هودي)"
    
    elif order_state == "waiting_for_product":
        text = user_input.strip().lower()
        
        # 1. Identify Product and Price
        price = 0
        product_name = ""
        
        if 'هودي' in text or 'hoodie' in text:
            price = 500
            product_name = "هودي"
        elif 'جاكت' in text or 'jacket' in text:
            price = 800
            product_name = "جاكت"
        elif 'بنطلون' in text or 'pants' in text:
            price = 400
            product_name = "بنطلون"
        else:
            return "عذراً، لم أفهم المنتج. المتاح: هودي، جاكت، بنطلون."

        # 2. Identify Quantity (extract number from text)
        quantity_search = re.findall(r'\d+', text)
        quantity = int(quantity_search[0]) if quantity_search else 1
        
        # 3. Store Data
        order_data['product'] = product_name
        order_data['quantity'] = quantity
        order_data['item_price'] = price
        order_data['total_price'] = (price * quantity) + 50 # Adding 50 for shipping
        
        order_state = "waiting_for_address"
        return f"تمام، اخترت {quantity} {product_name}.\nيرجى كتابة عنوان التوصيل:"
    
    elif order_state == "waiting_for_address":
        order_data['address'] = user_input.strip()
        
        bill = (
            f"✅ تم تأكيد الطلب!\n"
            f"👤 الاسم: {order_data['name']}\n"
            f"📦 المنتج: {order_data['quantity']} x {order_data['product']}\n"
            f"📍 العنوان: {order_data['address']}\n"
            f"💰 الإجمالي: {order_data['total_price']} جنيه (شامل التوصيل)\n"
            f"سيصلك خلال 3 أيام."
        )
        order_state = None # Reset state
        return bill

    # --- Normal AI Chat ---
    else:
        input_vec = vectorizer.transform([user_input]).toarray()
        prediction = model.predict(input_vec, verbose=0)
        predicted_intent = encoder.inverse_transform([np.argmax(prediction)])[0]
        confidence = np.max(prediction)
        
        if confidence < 0.4:
            return "عذراً، لم أفهم. هل تقصد الاستفسار عن الأسعار أو عمل طلب؟"
        
        if predicted_intent == "make_order":
            order_state = "waiting_for_name"
            order_data = {}
            return "🎉 لعمل طلب جديد، يرجى كتابة اسمك:"
        
        for intent in intents_data['intents']:
            if intent['tag'] == predicted_intent:
                return random.choice(intent['responses'])


# GUI Application
class ChatBotGUI:
    def __init__(self):
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")
        
        self.window = ctk.CTk()
        self.window.title("Fashion Store AI 🤖")
        self.window.geometry("500x700")
        
        # 1. Header
        self.header = ctk.CTkFrame(self.window, height=60, fg_color="#1f538d")
        self.header.pack(fill="x")
        self.title_label = ctk.CTkLabel(
            self.header, 
            text="🛍️ متجر الملابس الذكي", 
            font=("Arial", 20, "bold"),
            text_color="white"
        )
        self.title_label.pack(pady=15)

        # 2. Chat Area (Scrollable)
        self.chat_frame = ctk.CTkScrollableFrame(self.window, fg_color="transparent")
        self.chat_frame.pack(padx=10, pady=10, fill="both", expand=True)

        # 3. Input Area
        self.input_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        self.input_frame.pack(padx=10, pady=10, fill="x")

        # ENTRY FIELD: justify="right" ensures Arabic typing starts from right
        self.user_input = ctk.CTkEntry(
            self.input_frame, 
            placeholder_text="اكتب رسالتك هنا...", 
            font=("Arial", 14),
            height=45,
            justify="right" 
        )
        self.user_input.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.user_input.bind("<Return>", lambda e: self.send_message())

        self.send_btn = ctk.CTkButton(
            self.input_frame, 
            text="إرسال ➤", 
            width=80, 
            height=45,
            fg_color="#00C853",
            hover_color="#009624",
            command=self.send_message
        )
        self.send_btn.pack(side="right")

        # Welcome message
        self.add_message("مرحباً! 👋\nأنا المساعد الذكي، اسألني عن الأسعار أو المنتجات أو قل 'عايز اطلب'.", "bot")

    def add_message(self, text, sender):
        """Adds a bubble message to the chat"""
        if sender == "user":
            bubble_color = "#1f6aa5" # User Blue
            align_side = "right"
            txt_color = "white"
        else:
            bubble_color = "#404040" # Bot Gray
            align_side = "left"
            txt_color = "#E0E0E0"

        msg_container = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        msg_container.pack(fill="x", pady=5)

        # TEXT LABEL: justify="right" forces Arabic text to align right inside the bubble
        bubble = ctk.CTkLabel(
            msg_container, 
            text=text, 
            font=("Arial", 14),
            fg_color=bubble_color,
            text_color=txt_color,
            corner_radius=15,
            padx=15, pady=10,
            justify="right", 
            wraplength=350 
        )
        
        bubble.pack(side=align_side, padx=10)
        
        self.window.update() 
        self.chat_frame._parent_canvas.yview_moveto(1.0)

    def send_message(self):
        text = self.user_input.get().strip()
        if text:
            self.add_message(text, "user")
            self.user_input.delete(0, "end")
            
            # Simple delay for realism
            self.window.after(500, lambda: self.get_bot_response(text))

    def get_bot_response(self, text):
        response = get_response(text)
        self.add_message(response, "bot")

    def run(self):
        self.window.mainloop()


if __name__ == "__main__":
    app = ChatBotGUI()
    app.run()