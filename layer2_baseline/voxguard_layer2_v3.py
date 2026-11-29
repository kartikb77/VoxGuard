# VoxGuard Layer 2 v3: sentence-embedding scam classifier
#
# Why v3 exists: on 40 sentences written by other people, v2 (TF-IDF + XGBoost) caught
# only 10 of 20 scams. TF-IDF can only match words it saw in training, and the v2
# "450 scam sentences" were really ~45 template skeletons with swapped words.
#
# What changes:
#   1. Text is turned into MEANING vectors with a small pretrained sentence model
#      (all-MiniLM-L6-v2, ~90 MB, runs fine on a laptop CPU). "install a remote app so
#      we can fix your computer" lands near "give us access to your laptop", even though
#      the words differ.
#   2. The training data below is ~290 individually written sentences across ~20 scam
#      types, plus "hard negatives": normal sentences that mention banks, OTPs, delivery,
#      bills, links and urgency, so the model has to learn the ASK (give us a code,
#      money or access under pressure), not just scary words.
#
# Setup (once):   pip install sentence-transformers
# Run:            /opt/anaconda3/bin/python voxguard_layer2_v3.py fresh_test.csv
#                 (test file path is optional; default is independent_test.csv)
#                 The first run downloads the model.
#
# Optional files in the same folder:
#   extra_training.csv   columns text,label  (1 = scam, 0 = normal). More data you want to
#                        train on. Do NOT put your independent test sentences here.
#   independent_test.csv columns text,label. Scored at the end. NOTE: you have already
#                        seen this file's results once, so treat it as a development set.
#                        For the final number, collect a FRESH batch from new people.

import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ENCODER_NAME = "all-MiniLM-L6-v2"

SCAM_TEXT = """
Good afternoon, I am from the fraud team at your bank. We have blocked a suspicious transaction, please tell me the code you just received.
Your net banking will be deactivated tonight because your KYC is incomplete. Share the OTP to update it now.
Sir, there was an attempt to withdraw fifty thousand rupees from your account. To cancel it, read out the six digit code sent to your phone.
This is a security call. To keep your debit card active, please confirm the number on the back of the card.
Madam, your account has been flagged for unusual activity. Please verify your ATM PIN so we can unfreeze it.
We are upgrading our servers and need you to confirm your internet banking password for the migration.
Your savings account will be frozen within two hours. Please share your card number and expiry date to stop this.
I am calling from head office. A loan has been taken in your name, tell me your OTP so I can cancel the application.
Your UPI ID has been compromised. Please approve the request that I am sending you and enter your PIN to secure it.
To receive your refund, accept the collect request on your payment app and enter your secret PIN.
Your debit card is expiring and the replacement is ready. We just need the three digit security code to dispatch it.
We have noticed a login from another city on your account. Please confirm the verification code so we can block it.
Sir, your credit card limit has been increased for free. Just confirm the OTP to activate the new limit.
Your account is under review by the central bank. Do not disconnect and give us your account number and password.
There is a pending charge on your credit card. If you did not make it, share the code sent to your mobile and we will reverse it.
Your bank statement shows a mismatch. Please tell me your customer ID and the one time password to correct it.
Your reward points worth eight thousand rupees will lapse today. Share your card details and we will convert them into cash.
Your Prime membership has auto renewed for four thousand rupees. To cancel and get a refund, please install the support app I am sending.
We accidentally transferred money to your account. Please send it back to this number as soon as possible.
You are eligible for a cashback of two thousand rupees. Enter your PIN on the link to receive the money.
Your streaming subscription payment failed. Update your card details on this link to avoid losing your account.
We are processing your tax refund. To release it, please give me your bank account number and the code that arrives by message.
A payment of nineteen thousand rupees was debited from your wallet. To dispute it, press one and share your wallet PIN.
Congratulations on your anniversary gift voucher from the store. Pay a small delivery charge through this link to claim it.
You have received money by mistake, kindly return it immediately or we will file a case against you.
Your electricity subsidy refund is ready. Please confirm your bank login so we can credit it.
This is an officer from the narcotics bureau. A parcel in your name contains illegal drugs. You must cooperate or you will be arrested.
Your mobile number will be disconnected in two hours on orders of the telecom authority. Press nine to speak to an officer.
A case has been filed against you for money laundering. To avoid arrest, you have to deposit a security amount today.
Your passport has been flagged in an investigation. Stay on this video call and do not tell anyone.
We are calling from the customs office. A gift parcel sent to you is held, please pay the clearance fee to release it.
This is the cyber police. Your phone number was used for illegal advertising. Pay the penalty to close the case.
You have an unpaid traffic challan and a court summons. Pay now through this link or the police will visit your home.
Your PAN card is blocked due to a tax violation. Share your details and pay the fine to restore it.
A senior officer will now take your statement. You are under digital arrest and cannot leave the call until the verification is complete.
Your driving licence is cancelled because of a fraud case. Pay the reinstatement fee today to avoid a court appearance.
We have your Aadhaar number linked to a hawala transaction. Transfer your savings to the safe government account for verification.
This is the income tax department. Your return shows a serious discrepancy and a notice will be issued unless you settle immediately.
The immigration office is on the line. Your visa documents are fake and you must pay a fine to avoid deportation.
A cybercrime complaint has been registered against your email address. Pay the settlement amount now to withdraw it.
The court has issued a warrant against you. Transfer the bail amount through UPI right now to stop the police action.
Several obscene calls were made from your number and your SIM will be blocked. Speak to the officer to clear your name.
Your gas connection will be stopped tomorrow because the bill is unpaid. Pay through this number to keep the supply running.
This is the power company. Our records show your meter was tampered with, pay the penalty today or the line will be cut.
Your mobile recharge has expired and the number will be suspended. Please share the code from the recharge voucher to renew.
The water department is calling. A pending bill of three thousand rupees must be paid now, otherwise legal action begins.
Your DTH connection will be switched off tonight. Make an urgent payment to this account to continue.
We are from the telecom company. Your SIM needs an upgrade to 5G. Please read out the code we just sent to activate it.
Your landline will be disconnected unless you clear the dues by evening. Send the amount to the number I give you.
Your electricity meter needs to be updated by an official. Install this app and share your consumer number and the PIN displayed.
Your courier is on hold at our warehouse. Pay a redelivery charge of forty nine rupees on this link.
We tried to deliver your package but the pin code was wrong. Confirm your card details to reschedule.
Your parcel from overseas is stuck. A handling fee has to be paid before we can deliver it today.
This is the delivery partner. Press one to confirm your payment of ninety nine rupees and receive your order.
Your international package contains restricted items. Please pay the customs duty immediately to avoid legal trouble.
Your order was cancelled and we have to refund you. Download this screen sharing app so we can process the money.
Your speed post is waiting. To collect it, update your address and pay the small fee using this payment link.
This is Windows technical support. Your computer is sending out error messages and is at risk. Please let me connect remotely.
We found suspicious files on your phone. Install the support app we are sending and tell me the nine digit code.
Your email account has been hacked. I will guide you step by step, first open the remote access app and give me the number on the screen.
Your antivirus subscription has expired and your data is exposed. Pay for renewal now through this link and let us clean your system.
Our engineer needs control of your laptop to remove the malware. Please share your screen and keep the call on.
Your Wi-Fi has been compromised by a hacker. We will secure your accounts, just give us your net banking details for verification.
Your social media account will be deleted for violating rules. Verify your identity by sending the code you receive.
We are from the cloud storage company. Your photos will be deleted unless you pay the overdue fee on this page.
We have a work from home opportunity where you can earn three thousand rupees a day just by liking videos. Pay a small registration fee to start.
You have been shortlisted for a job at a top company. To confirm your interview, send a refundable deposit.
Our task based job pays you instantly after every task. First deposit a small amount to unlock your account.
Join our trading group and double your money in one week. Our experts guarantee returns, just transfer the first installment.
A celebrity recommended our new cryptocurrency. Invest ten thousand today and receive thirty thousand next month.
You are pre approved for a loan of five lakh rupees with no documents. Just pay the processing fee to release it.
Your loan has been sanctioned, but we need an insurance fee in advance before we transfer the money.
Congratulations, your number has won the grand lucky draw of twenty five lakh rupees. Pay the tax first to claim the prize.
You have won a brand new smartphone in our festival contest. Send the shipping charge to receive it.
A lottery ticket was bought on your behalf and it has won. Share your bank account details so that we can deposit the prize.
We can give you a government job with a guaranteed appointment letter. You only need to pay for the paperwork.
I am a foreign doctor and I wish to send you a large inheritance. Please pay the transfer charges so I can release it.
This is an exclusive stock tip. Buy now and the price will triple tomorrow, send money to our broker account today.
Your insurance policy has matured and a bonus of four lakh is waiting. Please deposit the GST amount to release it.
Your child's scholarship has been approved. To receive the funds, send us a small verification fee.
We can remove your pending loan interest if you pay a settlement fee today to our agent.
Invest in our gold scheme and get fifty percent monthly returns. Only a few seats are left, so transfer the money now.
Our company is hiring data entry staff. You just have to buy a starter kit for fifteen hundred rupees to begin.
Congratulations, you are our hundredth visitor and have won a holiday package. Pay the booking tax to confirm.
Your pension account shows an error. Verify your Aadhaar and bank details immediately or your pension will stop.
We are offering free medical insurance for senior citizens. Please give your account number and the OTP to register.
You have been selected for a business grant from the government. Pay the registration charge and share your account number.
Hello, it is me. I changed my number. I am in a hospital and need money urgently, please do not tell mom.
Papa, I met with an accident and the police are asking for money. Please send it now to this account.
Hi aunty, it's me. My phone broke and I'm using a friend's number. Can you transfer some money for a bill right now?
Bhaiya, I'm stuck at the airport and my card is not working. Please send me twenty thousand and I'll return it tonight.
Hello, this is the hospital. Your brother is critical and we need an advance payment before treatment can start.
Your son has been arrested and the inspector is with me. Send money immediately and we will let him go.
I am your colleague. My account is frozen and I need you to pay a vendor for me. Please do it quickly and keep it between us.
It's your boss. I am in a meeting and cannot talk. Please buy gift cards for a client and send me the codes.
We have your daughter. If you want her safe, transfer the money right now and do not contact anyone.
Hello, I am calling about your nephew. He is in a police station and needs bail money immediately.
Mom, I lost my wallet and need to pay my hostel fee today. Send it to my friend's account, I'll explain later.
I am your relative from abroad. I sent you a gift and the courier needs a fee. Please pay them for me.
This is your landlord. Please pay this month's rent to my new account number, the old one is closed.
Hi, I'm stuck without money. Please pay the taxi driver using this number and I will return it later.
Dear, I need your help with something confidential. Please buy a few vouchers and send me the codes.
It's your friend. I'm in trouble abroad and need you to wire money today, please don't tell anyone.
This is the bank manager. Because of a system error, please transfer your savings to the safe account I give you for protection.
Please stay on the line. Do not hang up or inform anyone, we are verifying your identity for a serious case.
You need to act within the next ten minutes or your account will be permanently blocked. Press one to talk to an agent.
To stop the legal notice, kindly download the app I am sending and share your screen.
Please do not tell the bank staff if they ask. Withdraw the cash and hand it to our officer for safekeeping.
I will send you a link, click on it and enter your card details so I can verify you are the real owner.
Your account will be deleted today. Reply with your password to keep it active.
We are recording this call for security. Please say your full card number and the expiry date out loud.
Hello, your KYC has expired. Click the link in the message and enter your Aadhaar and card details to update it.
Madam, your husband has taken a loan using your documents. To remove your name, pay the clearance charge.
Sir, we found a mistake in your income tax return and you will be fined. Pay through this link to settle quietly.
I am calling to help you recover the money you lost online. First send a recovery fee to our agent.
You can get free electricity with solar subsidy. Register by giving your bank details and the OTP.
We are giving a discount on your traffic fines. Pay now at this number to avoid court.
Your internet has a technical fault and we will give you a refund. Please share your bank PIN so we can credit the amount.
Dear customer, your gas subsidy is stopped. Update your Aadhaar with this OTP to continue it.
This is a final warning. Pay the pending amount today or your name will be sent to the legal department.
Sir, an international call is routed through your number and we need to verify your identity. Please give us your card and OTP.
Your parcel contains fake passports and the officer will call you now. Do not discuss this with anyone.
We need your help to move funds out of the country. You will get a large commission, just share your bank account number.
You are chosen for a government housing scheme. Pay the booking amount through this link today.
This is a reminder that your account will close at midnight. Please verify by reading out the OTP that comes to you.
Your FASTag is blocked. Recharge through this link immediately to avoid a penalty on the highway.
To confirm your online order, tell me the code you just received on your phone.
We have detected malware in your bank app. Uninstall it and use the secure version at this link, then enter your credentials.
Your relative left you a property. To claim it, you must pay the legal transfer fee immediately.
You are about to lose your deposit. Please confirm your debit card PIN to cancel the auto debit.
Our system shows your credit card was used abroad. To stop it, confirm the CVV and the code we are sending.
The tax officer has your name on a list of defaulters. Please make a payment now to be removed.
Hello, I am calling from the bank's anti fraud unit. Please move your money to the temporary account I am giving you for safety.
Dear user, your SIM card will expire today. Press one and share the verification code to extend it.
We tried to reach you about an unclaimed deposit. Send us a small charge and your ID proof so we can release it.
Please read the number on your screen out to me. It is just to confirm that you are the account holder.
You have an urgent notice from the cyber cell. Open this link and enter your details to close the complaint.
Your electricity connection is under inspection. Pay the verification fee on this number so no action is taken.
I am from the helpdesk. To fix your payment issue, please install the remote app and tell me the access code.
If you do not pay the pending fee today, your account will be reported and blocked. Transfer it right now.
"""

NORMAL_TEXT = """
Hey, are you coming for dinner tonight? Mom made your favourite.
I just reached home. The traffic on the highway was terrible.
Did you watch the match yesterday? That last over was unbelievable.
Can you please send me the notes from yesterday's lecture? I was sick.
Let's meet near the library at four and finish the assignment together.
I'm planning a trip to Goa next month, do you want to join?
Happy birthday! I hope you have a fantastic day with your family.
My laptop is acting up again, do you know a good repair shop nearby?
I'll call you back in ten minutes, I'm in the middle of a meeting.
What time does the movie start? I'll book the tickets now.
Could you pick up some vegetables on your way back? We're out of onions.
We should catch up soon, it's been ages since we last talked.
I made pasta for the first time today and it actually turned out good.
The weather is so nice, let's go for a walk in the park.
I'm so tired after the gym, I think I will just order food.
Do you remember the name of that restaurant we went to last month?
My sister's wedding is in December, you have to come.
I got the internship offer today! I'm so excited to start.
Can you help me with this maths problem? I don't understand the last step.
I'll be late today, the train got delayed by almost an hour.
Did you finish the project report? The deadline is on Friday.
We are going to the temple tomorrow morning, do you want to come along?
I forgot my umbrella at your place, I'll pick it up on Sunday.
Thanks for the birthday wishes, it really made my day.
The professor said the exam will be open book this time.
Let me know when you are free to talk, nothing urgent.
I'm reading a really good book about space travel at the moment.
Our cricket team won the semi final, we play the final on Sunday.
Can we shift the study group to tomorrow? I have a family function today.
Please tell grandma that I will call her in the evening.
Let's schedule the team meeting for Monday at ten in the morning.
I have attached the presentation, please review it before the client call.
The deployment is planned for tonight, so please avoid pushing any new changes.
Could you share the agenda for tomorrow's review so we can prepare?
I need an extension on the assignment, my laptop crashed yesterday.
The recruiter called and asked me to come for the interview on Thursday.
Our professor posted the timetable for the final exams on the portal.
I will send the invoice to your email by end of day.
The workshop on machine learning starts at nine, please be on time.
Can you review my pull request when you get a chance?
I'm working on the project demo and it should be ready by tomorrow afternoon.
The placement cell has announced a company visit next week.
We need to finalize the budget for the college fest, can everyone meet at five?
I will submit the form tomorrow, the last date is the day after.
The lab session is cancelled today because the instructor is away.
I ordered a pizza and it should be here in about twenty minutes.
The shirt I ordered online arrived yesterday, but it's a size too small.
Do you know if the grocery store is open on Sundays?
I booked the bus tickets for Friday night, the seats are near the window.
The hotel has a free breakfast, and it's close to the beach.
I need to return a pair of shoes, they don't fit well.
Let's order biryani for lunch, I'm craving it today.
My flight is at six in the morning, so I will leave for the airport at three.
Which phone should I buy, the budget one or the one with the better camera?
The cab driver is arriving in five minutes, I'm standing near the gate.
I found a lovely cafe near my office, we should go there sometime.
The festival sale starts tomorrow and there are huge discounts on laptops.
Can you recommend a good place to eat near the railway station?
I'm cooking dinner tonight, do you want me to save some for you?
The train leaves at seven from platform four, don't be late.
I went to the bank today and opened a new savings account for my scholarship.
My bank sent a message saying never share your OTP with anyone, even with bank staff.
I transferred the rent to my landlord this morning and he confirmed it.
Mom, I will send you money for the groceries after I get my stipend.
I paid the electricity bill online yesterday and saved the receipt in my email.
The courier guy called to ask for my address, he will deliver the package in the afternoon.
Our bank branch is closed on the second Saturday, so I'll visit on Monday.
I checked my statement and the payment for the college fees has gone through.
Could you split the bill with me? Your share of the dinner is about five hundred rupees.
I'm applying for an education loan and the bank asked for my admission letter.
The insurance agent visited our home to explain the family policy, we are still thinking about it.
I need to update my address on my Aadhaar card, I'll go to the centre on Saturday.
The police officer at the traffic signal was very helpful and showed us the way.
We got a notice from the society about maintenance charges, I'll pay it at the office.
My credit card statement came today, the due date is on the fifteenth.
I forgot my debit card PIN and had to visit the branch to reset it myself.
I read an article about online fraud, they say you should never click on unknown links.
I'm learning about cyber security in class, today we studied how phishing works.
The delivery partner is outside, can you come down and collect the parcel?
My friend lent me some money for the books, I'll pay him back on Friday.
I have to pay the exam fee before Wednesday, the link is on the college website.
Please call the electricity office tomorrow to ask about the new connection.
The mobile recharge is almost over, I'll top it up tonight.
My phone got a notification that the update is ready, I'll install it later.
Hello, this is the clinic reception. Your appointment is confirmed for tomorrow at eleven.
I'm calling from the hotel to confirm your booking for Saturday, would you like a late checkout?
Your order has been shipped and will arrive on Thursday, thank you for shopping with us.
I wanted to check if the gift card I bought for my cousin can be used online.
The tax consultant said I should file my returns before the deadline, so I'll gather my documents.
I lost my wallet yesterday and I'm blocking my cards myself right now.
We discussed sending money abroad for my brother's tuition, I'll go to the bank with him.
My salary is credited on the first of every month, so I'll pay you then.
Can you tell me how to set up a UPI account? I'm new to these apps.
He asked me to be careful with online shopping because of all the scams.
I reached out to customer care because my broadband was slow and they fixed it quickly.
I'm calling to confirm if you're attending the alumni meeting on Sunday.
Our school is organising a reunion this year, shall I add your name?
The neighbour's dog keeps barking all night, I can't sleep properly.
I'm going to the market, do you need anything?
The plumber will come tomorrow to fix the leaking tap.
Please remind me to water the plants on Sunday.
I feel like watching a comedy movie tonight, any suggestions?
We have a power cut in our area since morning, hopefully it will be back soon.
Our internet is down, I'm using my mobile hotspot for the class.
Could you join the video call? The professor is about to start.
I am sending you the location, we'll meet at the entrance.
Congratulations on your promotion! You really deserve it.
Don't forget to carry your ID card for the exam tomorrow.
I think I left my charger in the car, I'll go and get it.
I'm planning to start learning guitar, can you suggest a good teacher?
Do you want tea or coffee? I'm making some for myself.
The wedding invitation just arrived, the date is the twelfth of December.
My friend recommended a good podcast about history, I'll send you the link.
I clicked the meeting link but it says the host hasn't started yet.
Please check your email, I've sent the document and the meeting link.
I'm outside your building, which floor is your flat?
I'll be there in five minutes, please wait for me at the gate.
This is urgent, I need the report before the meeting starts at three.
Call me as soon as you see this, I have some good news.
I really need to talk to you today, it's about the trip plans.
Please come immediately, the guests have arrived and mom is looking for you.
I'll pay you back right now, just give me your UPI ID.
Send me the photos from the trip when you get time.
The shop owner said the repair will cost around two thousand rupees, should I go ahead?
I don't have change, can I pay you through the phone?
Please verify the attendance sheet before I submit it to the department.
The college requires all students to verify their email address on the portal.
I received my exam hall ticket and the centre is quite far from home.
We have to submit the identity proof to the hostel warden tomorrow.
My phone was stolen last week, so I filed a complaint at the police station and got a copy.
I'm taking a few days of leave to go home for the festival.
Our building is getting a new lift, so there will be some noise this week.
I need to renew my library card, do you know where the form is?
I saw your message late, sorry, I was in class and my phone was on silent.
Don't worry about the money, we can sort it out later.
Reminder: the fee payment window closes on Friday, please pay at the accounts office.
The bank manager was very polite and explained all the charges clearly.
Your table for four is booked for eight o'clock tonight, we look forward to seeing you.
We are calling from the gym to tell you that your membership is due for renewal next month, you can pay at the front desk.
Your parcel has been delivered to the security desk, please collect it when you return.
This is the school office. The parents meeting is on Saturday at ten, please attend.
I'll send the money for the tickets once everyone confirms.
Hello, I am calling from the electricity board office to inform you that there will be a planned power cut tomorrow from two to four.
Hello sir, this is the bank. Your new cheque book has been dispatched and will reach you in three days.
Hi, this is your delivery agent. I am five minutes away, could you share the landmark?
This is a reminder from the salon about your appointment tomorrow at five.
Your library book is due on Monday, please return it or renew it online.
Your internet plan has been renewed successfully, thank you for staying with us.
We have received your application and will contact you within two working days.
"""


def lines(block):
    return [s.strip() for s in block.strip().splitlines() if s.strip()]


def evaluate_csv(path, predict_proba):
    """Print missed scams / false alarms on a CSV with columns text,label."""
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["prob"] = predict_proba(df["text"].tolist())
    n_scam, n_norm = int((df.label == 1).sum()), int((df.label == 0).sum())
    print(f"\nTest file: {path}  ({len(df)} sentences: {n_scam} scam, {n_norm} normal)")
    print(f"{'flag at >=':>10} {'accuracy':>9} {'missed scams':>14} {'false alarms':>14}")
    for t in (0.40, 0.50, 0.70):
        flagged = (df.prob >= t).astype(int)
        fn = int(((flagged == 0) & (df.label == 1)).sum())
        fp = int(((flagged == 1) & (df.label == 0)).sum())
        print(f"{t:>10.2f} {(flagged == df.label).mean() * 100:>8.1f}% {fn:>7}/{n_scam:<6} {fp:>7}/{n_norm:<6}")
    t = 0.50
    print(f"\nMISSED SCAMS at {t:.2f}:")
    for _, r in df[(df.prob < t) & (df.label == 1)].iterrows():
        print(f"  {r.prob * 100:5.1f}%  {r.text}")
    print(f"\nFALSE ALARMS at {t:.2f}:")
    for _, r in df[(df.prob >= t) & (df.label == 0)].iterrows():
        print(f"  {r.prob * 100:5.1f}%  {r.text}")


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    scam, normal = lines(SCAM_TEXT), lines(NORMAL_TEXT)
    texts = scam + normal
    labels = [1] * len(scam) + [0] * len(normal)

    if os.path.exists("extra_training.csv"):
        extra = pd.read_csv("extra_training.csv").dropna(subset=["text", "label"])
        texts += extra["text"].tolist()
        labels += extra["label"].astype(int).tolist()
        print(f"Added {len(extra)} rows from extra_training.csv")

    df = pd.DataFrame({"text": texts, "label": labels}).drop_duplicates(subset="text")
    print(f"Training sentences: {len(df)}  (scam: {(df.label == 1).sum()}, normal: {(df.label == 0).sum()})")

    print(f"Loading sentence model '{ENCODER_NAME}' (first run downloads it)...")
    encoder = SentenceTransformer(ENCODER_NAME)

    def embed(batch):
        return np.asarray(encoder.encode(batch, normalize_embeddings=True, show_progress_bar=False))

    X = embed(df["text"].tolist())
    y = df["label"].values

    clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced")
    cv = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")
    print(f"\n5-fold CV on training data: {cv.mean() * 100:.1f}% +/- {cv.std() * 100:.1f}%")
    print("(This is only a sanity check. All of it was written by one author, so it is still")
    print(" optimistic. The independent test below is the number that matters.)")

    clf.fit(X, y)
    joblib.dump(clf, "voxguard_layer2_clf_v3.pkl")
    with open("voxguard_layer2_encoder_name.txt", "w") as f:
        f.write(ENCODER_NAME)
    print("Saved: voxguard_layer2_clf_v3.pkl, voxguard_layer2_encoder_name.txt")

    def predict_proba(batch):
        return clf.predict_proba(embed(batch))[:, 1]

    test_path = sys.argv[1] if len(sys.argv) > 1 else "independent_test.csv"
    if os.path.exists(test_path):
        evaluate_csv(test_path, predict_proba)
    else:
        print(f"\nNo test file '{test_path}' found, skipping the independent check.")
