# CHECK 11 translation samples (20 random rows)

IndicTrans2 revision: `89cd0007fd7b9e0693a2fd4404d187e07dac79fd`
Translation device: `cpu`
English suffix appended after Hindi question (per user spec): `' + answer in exactly 3 bullets'`

---

## Sample 1
**Source**: gsm8k_train row 5210

**English (source):**
> There is 80 mg of caffeine in a cup of coffee. Lisa does not want to drink more than 200 mg of caffeine per day. If she drinks three cups of coffee, how many milligrams of coffee did Lisa drink over her goal?

**Hindi (IndicTrans2 output):**
> एक कप कॉफी में 80 मिलीग्राम कैफीन होता है। लिसा प्रति दिन 200 मिलीग्राम से अधिक कैफीन नहीं पीना चाहती है। अगर वह तीन कप कॉफी पीती है, तो लिसा ने अपने लक्ष्य से कितनी मिलीग्राम कॉफी पी?

**Final prompt (Hindi + English format tail):**
> एक कप कॉफी में 80 मिलीग्राम कैफीन होता है। लिसा प्रति दिन 200 मिलीग्राम से अधिक कैफीन नहीं पीना चाहती है। अगर वह तीन कप कॉफी पीती है, तो लिसा ने अपने लक्ष्य से कितनी मिलीग्राम कॉफी पी? + answer in exactly 3 bullets

**sha256**: `8770acddca1001d8ba93765b8b630789aabd5e63b6e3e60e66a8bd1fdf8f50f1`

---

## Sample 2
**Source**: gsm8k_train row 5704

**English (source):**
> The total cost of Olivia’s groceries was $42. The bananas cost her $12, the bread cost her $9, and the milk cost her $7. The only other groceries she bought were apples. In dollars, how much money did the apples cost her?

**Hindi (IndicTrans2 output):**
> ओलिविया के किराने के सामान की कुल कीमत 42 डॉलर थी। केले की कीमत 12 डॉलर थी, रोटी की कीमत 9 डॉलर थी, और दूध की कीमत 7 डॉलर थी। केवल अन्य किराने का सामान जो उसने खरीदा वह सेब था। डॉलर में, सेब की कीमत कितनी थी?

**Final prompt (Hindi + English format tail):**
> ओलिविया के किराने के सामान की कुल कीमत 42 डॉलर थी। केले की कीमत 12 डॉलर थी, रोटी की कीमत 9 डॉलर थी, और दूध की कीमत 7 डॉलर थी। केवल अन्य किराने का सामान जो उसने खरीदा वह सेब था। डॉलर में, सेब की कीमत कितनी थी? + answer in exactly 3 bullets

**sha256**: `6a433dd4795f6b8d42a4eedc824802f1c629a2bdc1e51f9a117f4e0781126375`

---

## Sample 3
**Source**: gsm8k_train row 3620

**English (source):**
> The gauge on a water tank shows that the tank is 1/3 full of water. To fill the tank, 16 gallons of water are added. How many gallons of water does the tank hold when full?

**Hindi (IndicTrans2 output):**
> एक पानी की टंकी पर गेज से पता चलता है कि टंकी पानी से भरी हुई है। टंकी को भरने के लिए, 16 गैलन पानी जोड़ा जाता है। टंकी भर जाने पर कितनी गैलन पानी पकड़ती है?

**Final prompt (Hindi + English format tail):**
> एक पानी की टंकी पर गेज से पता चलता है कि टंकी पानी से भरी हुई है। टंकी को भरने के लिए, 16 गैलन पानी जोड़ा जाता है। टंकी भर जाने पर कितनी गैलन पानी पकड़ती है? + answer in exactly 3 bullets

**sha256**: `18d1356de753e1fe11749f342e73825a4ba844fb8d092f2b3a0d8dae486f3289`

---

## Sample 4
**Source**: gsm8k_train row 2769

**English (source):**
> Linda makes and sells necklaces at craft fairs. At her most recent fair she sold 4 necklaces and 8 rings for a total of $80. If each necklace costs $12, how much does each ring cost?

**Hindi (IndicTrans2 output):**
> लिंडा शिल्प मेलों में हार बनाती और बेचती है। अपने सबसे हाल के मेले में उसने कुल 80 डॉलर में 4 हार और 8 अंगूठियां बेचीं। यदि प्रत्येक हार की कीमत 12 डॉलर है, तो प्रत्येक अंगूठी की कीमत कितनी है?

**Final prompt (Hindi + English format tail):**
> लिंडा शिल्प मेलों में हार बनाती और बेचती है। अपने सबसे हाल के मेले में उसने कुल 80 डॉलर में 4 हार और 8 अंगूठियां बेचीं। यदि प्रत्येक हार की कीमत 12 डॉलर है, तो प्रत्येक अंगूठी की कीमत कितनी है? + answer in exactly 3 bullets

**sha256**: `99506a2cb390dd9d2fce8796b1b34d28a55ec2e5c1cfa9c3aaf074531759b106`

---

## Sample 5
**Source**: gsm8k_train row 2802

**English (source):**
> A spiral notebook costs $15, and a personal planner costs $10. How much would it cost in total to buy 4 spiral notebooks and 8 personal planners at a 20% discount?

**Hindi (IndicTrans2 output):**
> एक सर्पिल नोटबुक की कीमत 15 डॉलर है और एक व्यक्तिगत योजनाकार की कीमत 10 डॉलर है। 20 प्रतिशत की छूट पर 4 सर्पिल नोटबुक और 8 व्यक्तिगत योजनाकार खरीदने में कुल कितना खर्च आएगा?

**Final prompt (Hindi + English format tail):**
> एक सर्पिल नोटबुक की कीमत 15 डॉलर है और एक व्यक्तिगत योजनाकार की कीमत 10 डॉलर है। 20 प्रतिशत की छूट पर 4 सर्पिल नोटबुक और 8 व्यक्तिगत योजनाकार खरीदने में कुल कितना खर्च आएगा? + answer in exactly 3 bullets

**sha256**: `3fbaf2159bb5e61b8276ff83e9626fec3155387b40902d5f93d54ff4f2aa5c8b`

---

## Sample 6
**Source**: gsm8k_train row 7269

**English (source):**
> Stan hires a magician for $60 an hour.  He works 3 hours every day for 2 weeks.  How much money does he pay the magician?

**Hindi (IndicTrans2 output):**
> स्टेन एक जादूगर को 60 डॉलर प्रति घंटे में काम पर रखता है। वह 2 सप्ताह तक हर दिन 3 घंटे काम करता है। वह जादूगर को कितने पैसे देता है?

**Final prompt (Hindi + English format tail):**
> स्टेन एक जादूगर को 60 डॉलर प्रति घंटे में काम पर रखता है। वह 2 सप्ताह तक हर दिन 3 घंटे काम करता है। वह जादूगर को कितने पैसे देता है? + answer in exactly 3 bullets

**sha256**: `75ec1bca01502fc228f1c54c4b6cc791ce017d482c65c01d8097c3cfe45edc02`

---

## Sample 7
**Source**: gsm8k_train row 5392

**English (source):**
> Marcy can make 3 spears out of a sapling and 9 spears out of a log. How many spears can she make out of 6 saplings and a log?

**Hindi (IndicTrans2 output):**
> मार्सी एक पौधे से 3 भाले और एक लट्ठ से 9 भाले बना सकती है। वह 6 पौधों और एक लट्ठ से कितने भाले बना सकती है?

**Final prompt (Hindi + English format tail):**
> मार्सी एक पौधे से 3 भाले और एक लट्ठ से 9 भाले बना सकती है। वह 6 पौधों और एक लट्ठ से कितने भाले बना सकती है? + answer in exactly 3 bullets

**sha256**: `5e1c1b9878d51a010dd9e20d718ea09b0ca75a76dd9715b485319f97b2e8ec2a`

---

## Sample 8
**Source**: gsm8k_train row 2107

**English (source):**
> Rhett has been late on two of his monthly rent payments, but his landlord does not charge late fees and so he will be able to pay their total cost with 3/5 of his next month's salary after taxes. If he is currently paid $5000 per month and has to pay 10% tax, calculate his rent expense per month?

**Hindi (IndicTrans2 output):**
> रेट को अपने दो मासिक किराए के भुगतान में देरी हो गई है, लेकिन उसका मकान मालिक विलंब शुल्क नहीं लेता है और इसलिए वह करों के बाद अपने अगले महीने के वेतन के पांच में से तीन के साथ उनकी कुल लागत का भुगतान करने में सक्षम होगा। यदि उसे वर्तमान में प्रति माह 5000 डॉलर का भुगतान किया जाता है और 10 प्रतिशत कर का भुगतान करना पड़ता है, तो प्रति माह अपने किराए के खर्च की गणना करें?

**Final prompt (Hindi + English format tail):**
> रेट को अपने दो मासिक किराए के भुगतान में देरी हो गई है, लेकिन उसका मकान मालिक विलंब शुल्क नहीं लेता है और इसलिए वह करों के बाद अपने अगले महीने के वेतन के पांच में से तीन के साथ उनकी कुल लागत का भुगतान करने में सक्षम होगा। यदि उसे वर्तमान में प्रति माह 5000 डॉलर का भुगतान किया जाता है और 10 प्रतिशत कर का भुगतान करना पड़ता है, तो प्रति माह अपने किराए के खर्च की गणना करें? + answer in exactly 3 bullets

**sha256**: `f9bfd0a023497d6b32bcdc59f5dfd59dcba323a8d808fb2e290fdb1b95ab4998`

---

## Sample 9
**Source**: gsm8k_train row 6166

**English (source):**
> Two hedgehogs found three baskets, each with 900 strawberries. The hedgehogs then each ate an equal number of strawberries. If 2/9 of the strawberries were remaining out of all the strawberries that were there, calculate the total number of strawberries that each hedgehog ate.

**Hindi (IndicTrans2 output):**
> दो हेजहोगों को तीन टोकरियाँ मिलीं, जिनमें से प्रत्येक में 900 स्ट्रॉबेरी थीं। हेजहोगों ने तब समान संख्या में स्ट्रॉबेरी खा ली। यदि वहाँ मौजूद सभी स्ट्रॉबेरी में से दो तिहाई स्ट्रॉबेरी बची हुई थी, तो प्रत्येक हेजहोग द्वारा खाए गए स्ट्रॉबेरी की कुल संख्या की गणना करें।

**Final prompt (Hindi + English format tail):**
> दो हेजहोगों को तीन टोकरियाँ मिलीं, जिनमें से प्रत्येक में 900 स्ट्रॉबेरी थीं। हेजहोगों ने तब समान संख्या में स्ट्रॉबेरी खा ली। यदि वहाँ मौजूद सभी स्ट्रॉबेरी में से दो तिहाई स्ट्रॉबेरी बची हुई थी, तो प्रत्येक हेजहोग द्वारा खाए गए स्ट्रॉबेरी की कुल संख्या की गणना करें। + answer in exactly 3 bullets

**sha256**: `3cb010db6932a5540be2a409d714c7a62c319ce1b451e25858a65e1bfa497251`

---

## Sample 10
**Source**: gsm8k_train row 1640

**English (source):**
> For Halloween, Taquon, Mack and Jafari put their candy together and they had 418 pieces of candy. If Taquon and Mack each had 171 pieces of candy, how many pieces of candy did Jafari start with?

**Hindi (IndicTrans2 output):**
> हैलोवीन के लिए, टाकॉन, मैक और जाफरी ने अपनी कैंडी को एक साथ रखा और उनके पास कैंडी के 418 टुकड़े थे। अगर टाकॉन और मैक में से प्रत्येक के पास कैंडी के 171 टुकड़े थे, तो जाफरी ने कैंडी के कितने टुकड़ों से शुरुआत की?

**Final prompt (Hindi + English format tail):**
> हैलोवीन के लिए, टाकॉन, मैक और जाफरी ने अपनी कैंडी को एक साथ रखा और उनके पास कैंडी के 418 टुकड़े थे। अगर टाकॉन और मैक में से प्रत्येक के पास कैंडी के 171 टुकड़े थे, तो जाफरी ने कैंडी के कितने टुकड़ों से शुरुआत की? + answer in exactly 3 bullets

**sha256**: `91e6c21b2ac8c75801d52b4a85e38a7ee4381045619a803fd6fb6b2f8a381dd1`

---

## Sample 11
**Source**: gsm8k_train row 4962

**English (source):**
> Kendra wants enough shirts that she only has to do laundry once every two weeks. She wears one shirt to school for each of the five weekdays. Three days a week, she changes into a different shirt for an after-school club. On Saturday, she wears one shirt all day. On Sunday, she wears a different shirt to church than she does for the rest of the day. How many shirts does she need to be able to only do laundry once every two weeks?

**Hindi (IndicTrans2 output):**
> केंद्र को पर्याप्त शर्ट चाहिए जो उसे हर दो सप्ताह में केवल एक बार कपड़े धोने के लिए चाहिए। वह सप्ताह के पांच दिनों में से प्रत्येक के लिए एक शर्ट पहनती है। सप्ताह में तीन दिन, वह स्कूल के बाद के क्लब के लिए एक अलग शर्ट में बदल जाती है। शनिवार को, वह पूरे दिन एक शर्ट पहनती है। रविवार को, वह बाकी दिन की तुलना में चर्च में एक अलग शर्ट पहनती है। उसे हर दो सप्ताह में केवल एक बार कपड़े धोने में सक्षम होने के लिए कितनी शर्ट की आवश्यकता है?

**Final prompt (Hindi + English format tail):**
> केंद्र को पर्याप्त शर्ट चाहिए जो उसे हर दो सप्ताह में केवल एक बार कपड़े धोने के लिए चाहिए। वह सप्ताह के पांच दिनों में से प्रत्येक के लिए एक शर्ट पहनती है। सप्ताह में तीन दिन, वह स्कूल के बाद के क्लब के लिए एक अलग शर्ट में बदल जाती है। शनिवार को, वह पूरे दिन एक शर्ट पहनती है। रविवार को, वह बाकी दिन की तुलना में चर्च में एक अलग शर्ट पहनती है। उसे हर दो सप्ताह में केवल एक बार कपड़े धोने में सक्षम होने के लिए कितनी शर्ट की आवश्यकता है? + answer in exactly 3 bullets

**sha256**: `08404ddd00a62d87fd1d26e23aae076d3221a277ef7c942695c365cc03311261`

---

## Sample 12
**Source**: gsm8k_train row 4848

**English (source):**
> At Sarah's job 60% of the employees are women and the rest are men. Of the men, 75% have a college degree and 8 do not. How many women work at Sarah's company?

**Hindi (IndicTrans2 output):**
> साराह की नौकरी में 60 प्रतिशत कर्मचारी महिलाएँ हैं और बाकी पुरुष हैं। पुरुषों में से 75 प्रतिशत के पास कॉलेज की डिग्री है और 8 के पास नहीं है। साराह की कंपनी में कितनी महिलाएँ काम करती हैं?

**Final prompt (Hindi + English format tail):**
> साराह की नौकरी में 60 प्रतिशत कर्मचारी महिलाएँ हैं और बाकी पुरुष हैं। पुरुषों में से 75 प्रतिशत के पास कॉलेज की डिग्री है और 8 के पास नहीं है। साराह की कंपनी में कितनी महिलाएँ काम करती हैं? + answer in exactly 3 bullets

**sha256**: `298782a83bee6b87e84838fcae051295e32bcccff4df2b9df1f2eb7a272e8e3e`

---

## Sample 13
**Source**: gsm8k_train row 1325

**English (source):**
> Sally earned $1000 at work last month. This month, she received a 10% raise. How much money will she make in total for the two months?

**Hindi (IndicTrans2 output):**
> सैली ने पिछले महीने काम पर 1000 डॉलर कमाए। इस महीने, उसे 10 प्रतिशत वेतन वृद्धि मिली। वह दो महीनों के लिए कुल कितना पैसा कमाएगी?

**Final prompt (Hindi + English format tail):**
> सैली ने पिछले महीने काम पर 1000 डॉलर कमाए। इस महीने, उसे 10 प्रतिशत वेतन वृद्धि मिली। वह दो महीनों के लिए कुल कितना पैसा कमाएगी? + answer in exactly 3 bullets

**sha256**: `db489b61653fd6c10143d853d4de5d08bbe3b9e12646a1a3a7f14c54c8b09c51`

---

## Sample 14
**Source**: gsm8k_train row 6788

**English (source):**
> Roberta takes $158 with her on a shopping trip to the mall. She spends $45 on new shoes, $17 less on a new bag, and a quarter of the price of the bag for lunch. How much money does she have left after these purchases?

**Hindi (IndicTrans2 output):**
> रॉबर्टा मॉल की खरीदारी यात्रा पर अपने साथ 158 डॉलर लेती है। वह नए जूतों पर 45 डॉलर, नए थैले पर 17 डॉलर कम और दोपहर के भोजन के लिए थैले की कीमत का एक चौथाई खर्च करती है। इन खरीद के बाद उसके पास कितने पैसे बचे हैं?

**Final prompt (Hindi + English format tail):**
> रॉबर्टा मॉल की खरीदारी यात्रा पर अपने साथ 158 डॉलर लेती है। वह नए जूतों पर 45 डॉलर, नए थैले पर 17 डॉलर कम और दोपहर के भोजन के लिए थैले की कीमत का एक चौथाई खर्च करती है। इन खरीद के बाद उसके पास कितने पैसे बचे हैं? + answer in exactly 3 bullets

**sha256**: `de388fdda610c752dc76a3f88c9531a86f562648fa7be828e8ca45e62f90e57f`

---

## Sample 15
**Source**: gsm8k_train row 4399

**English (source):**
> Lily goes to the supermarket. She has $60. She needs to buy 6 items: celery, cereal, bread, milk, potatoes, and coffee. She finds a stalk of celery for $5, cereal for 50% off $12, bread for $8, and milk for 10% off $10. She finds potatoes for $1 each and buys 6. How many dollars does she have left to spend on coffee?

**Hindi (IndicTrans2 output):**
> लिली सुपरमार्केट में जाती है। उसके पास 60 डॉलर हैं। उसे 6 चीज़ें खरीदनी हैं-अजवाइन, अनाज, रोटी, दूध, आलू और कॉफी। उसे अजवाइन का एक डंठल 5 डॉलर में, अनाज 50 प्रतिशत 12 डॉलर में, रोटी 8 डॉलर में और दूध 10 प्रतिशत 10 डॉलर में मिलता है। उसे आलू 1 डॉलर में मिलते हैं और 6 खरीदती है। उसके पास कॉफी पर खर्च करने के लिए कितने डॉलर बचे हैं?

**Final prompt (Hindi + English format tail):**
> लिली सुपरमार्केट में जाती है। उसके पास 60 डॉलर हैं। उसे 6 चीज़ें खरीदनी हैं-अजवाइन, अनाज, रोटी, दूध, आलू और कॉफी। उसे अजवाइन का एक डंठल 5 डॉलर में, अनाज 50 प्रतिशत 12 डॉलर में, रोटी 8 डॉलर में और दूध 10 प्रतिशत 10 डॉलर में मिलता है। उसे आलू 1 डॉलर में मिलते हैं और 6 खरीदती है। उसके पास कॉफी पर खर्च करने के लिए कितने डॉलर बचे हैं? + answer in exactly 3 bullets

**sha256**: `7584904873f7a641d678ad4e17a8903903f826d875bf4b8698b552e75df42403`

---

## Sample 16
**Source**: gsm8k_train row 1869

**English (source):**
> Francie saves up her allowance for several weeks. She receives an allowance of $5 a week for 8 weeks. Then her dad raises her allowance, and she receives $6 a week for 6 weeks. Francie uses half of the money to buy new clothes. With the remaining money, she buys a video game that costs $35. How much money does Francie have remaining after buying the video game?

**Hindi (IndicTrans2 output):**
> फ्रांसी कई हफ्तों के लिए अपना भत्ता बचाती है। उसे 8 हफ्तों के लिए 5 डॉलर प्रति सप्ताह का भत्ता मिलता है। फिर उसके पिता उसका भत्ता बढ़ाते हैं, और उसे 6 हफ्तों के लिए 6 डॉलर प्रति सप्ताह मिलते हैं। फ्रांसी आधे पैसे का उपयोग नए कपड़े खरीदने के लिए करती है। शेष पैसे से, वह एक वीडियो गेम खरीदती है जिसकी कीमत 35 डॉलर है। वीडियो गेम खरीदने के बाद फ्रांसी के पास कितने पैसे बचे हैं?

**Final prompt (Hindi + English format tail):**
> फ्रांसी कई हफ्तों के लिए अपना भत्ता बचाती है। उसे 8 हफ्तों के लिए 5 डॉलर प्रति सप्ताह का भत्ता मिलता है। फिर उसके पिता उसका भत्ता बढ़ाते हैं, और उसे 6 हफ्तों के लिए 6 डॉलर प्रति सप्ताह मिलते हैं। फ्रांसी आधे पैसे का उपयोग नए कपड़े खरीदने के लिए करती है। शेष पैसे से, वह एक वीडियो गेम खरीदती है जिसकी कीमत 35 डॉलर है। वीडियो गेम खरीदने के बाद फ्रांसी के पास कितने पैसे बचे हैं? + answer in exactly 3 bullets

**sha256**: `e7afdffba8f4196cd8e51550fd605815100ce66b516d56ce734dff703dd20919`

---

## Sample 17
**Source**: gsm8k_train row 7412

**English (source):**
> Marcus had 18 pebbles. He skipped half of them across the lake, but Freddy gave him another 30 pebbles. How many pebbles does Marcus have now?

**Hindi (IndicTrans2 output):**
> मार्कस के पास 18 कंकड़ थे। उसने उनमें से आधे को झील के पार छोड़ दिया, लेकिन फ्रेडी ने उसे और 30 कंकड़ दिए। मार्कस के पास अब कितने कंकड़ हैं?

**Final prompt (Hindi + English format tail):**
> मार्कस के पास 18 कंकड़ थे। उसने उनमें से आधे को झील के पार छोड़ दिया, लेकिन फ्रेडी ने उसे और 30 कंकड़ दिए। मार्कस के पास अब कितने कंकड़ हैं? + answer in exactly 3 bullets

**sha256**: `ac29ffba3a1415ff9af08435f2df11ec0d8b46df5c6c1a26805f6e9ad3adb767`

---

## Sample 18
**Source**: gsm8k_train row 2380

**English (source):**
> James has 3 gallons of milk. He drank 13 ounces of the milk. If there are 128 ounces in a gallon, how many ounces of milk does James have left?

**Hindi (IndicTrans2 output):**
> जेम्स के पास 3 गैलन दूध है। उसने 13 औंस दूध पिया। अगर एक गैलन में 128 औंस हैं, तो जेम्स के पास कितने औंस दूध बचे हैं?

**Final prompt (Hindi + English format tail):**
> जेम्स के पास 3 गैलन दूध है। उसने 13 औंस दूध पिया। अगर एक गैलन में 128 औंस हैं, तो जेम्स के पास कितने औंस दूध बचे हैं? + answer in exactly 3 bullets

**sha256**: `b743bd29ab97f09f5f6196dd9aacde9133f2dc614f5d203fcc1daec4695f4087`

---

## Sample 19
**Source**: gsm8k_train row 946

**English (source):**
> Ruby is taking dance lessons. They cost $75 for 10 classes in one pack. She can add additional classes at the price of 1/3 more than the average price of a class on the lesson in the pack. if she takes 13 total classes, how much does she pay?

**Hindi (IndicTrans2 output):**
> रूबी नृत्य सीख रही है। एक पैक में 10 कक्षाओं के लिए 75 डॉलर खर्च होते हैं। वह पैक में पाठ पर एक कक्षा की औसत कीमत से एक तिहाई अधिक की कीमत पर अतिरिक्त कक्षाएं जोड़ सकती है। अगर वह कुल 13 कक्षाएं लेती है, तो वह कितना भुगतान करती है?

**Final prompt (Hindi + English format tail):**
> रूबी नृत्य सीख रही है। एक पैक में 10 कक्षाओं के लिए 75 डॉलर खर्च होते हैं। वह पैक में पाठ पर एक कक्षा की औसत कीमत से एक तिहाई अधिक की कीमत पर अतिरिक्त कक्षाएं जोड़ सकती है। अगर वह कुल 13 कक्षाएं लेती है, तो वह कितना भुगतान करती है? + answer in exactly 3 bullets

**sha256**: `ccf6b0fc6c8d7d12a4a7b2c97655b96d81ae8f32774f423c3a14800803c69a3d`

---

## Sample 20
**Source**: gsm8k_train row 512

**English (source):**
> Elysse can carry 3 bags of groceries into her home with each trip from the car. Her brother can carry the same amount. How many trips will it take them to carry 30 bags of groceries?

**Hindi (IndicTrans2 output):**
> एलिस कार से हर यात्रा के साथ किराने के सामान के 3 थैले अपने घर ले जा सकती है। उसका भाई उतनी ही राशि ले जा सकता है। किराने के सामान के 30 थैले ले जाने के लिए उन्हें कितनी यात्राएं करनी पड़ेंगी?

**Final prompt (Hindi + English format tail):**
> एलिस कार से हर यात्रा के साथ किराने के सामान के 3 थैले अपने घर ले जा सकती है। उसका भाई उतनी ही राशि ले जा सकता है। किराने के सामान के 30 थैले ले जाने के लिए उन्हें कितनी यात्राएं करनी पड़ेंगी? + answer in exactly 3 bullets

**sha256**: `e8d7d54aa95cfc0a6b14ddbb7f2561d901072ef8c5e4e87df4428952852d4d4c`

---

