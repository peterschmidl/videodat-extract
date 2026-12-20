# Word lists

`spelling.py` uses these lists to correct estimated letters in recovered
texts. Both are general German word lists, not made for one magazine; one word
per line, UTF-8. Choose with `extract_vdb.py --spelling old|new`.

| File | Spelling | Words |
|---|---|---|
| `german-old-spelling.txt.gz` | before the reform of 1996 ("daß"), the default | 286,295 |
| `german-new-spelling.txt.gz` | after the reform ("dass") | 356,010 |

The magazines of 1995 were written in the old spelling. The German news
agencies and most newspapers changed over on 1 August 1999.

## german-old-spelling.txt.gz

Source: the word list of the Debian package `wogerman` (version 1:2-39),
file `/usr/share/dict/ogerman`, based on the dictionary
`hk2-deutsch` by Heinz Knutzen. Only words made of letters were kept, and three
comment lines were added at the top.

Copyright 1996-2002 Heinz Knutzen and others. License: GNU General Public
License, version 2 or later (GPL-2+, as stated in the copyright file of the
package). The author put the word lists under the GPL in 2002, see Debian bug
131124.

## german-new-spelling.txt.gz

Source: the word list of the Debian package `wngerman` (version
20161207-15), file `/usr/share/dict/ngerman`, made from the dictionary
`igerman98` by Björn Jacke. Three comment lines were added at the top.

Copyright 1999-2016 Björn Jacke and others. License: GNU General Public
License, version 2 or later (GPL-2+, as stated in the copyright file of the
package).
