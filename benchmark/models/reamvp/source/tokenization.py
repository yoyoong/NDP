# Derived without semantic changes from pinned MIT-licensed data_utils/merge_data.py.
# See ReaMVP_LICENSE and provenance.json.
Elements_2 = ['He', 'Li', 'Be', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'Cl', 'Ar', 'Ca', 'Sc', 'Ti', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg']
Elements_2_lower = ['he', 'li', 'be', 'ne', 'na', 'mg', 'al', 'si', 'cl', 'ar', 'ca', 'sc', 'ti', 'cr', 'mn', 'fe', 'co', 'ni', 'cu', 'zn', 'ga', 'ge', 'as', 'se', 'br', 'kr', 'rb', 'sr', 'zr', 'nb', 'mo', 'tc', 'ru', 'rh', 'pd', 'ag', 'cd', 'in', 'sn', 'sb', 'te', 'xe', 'cs', 'ba', 'la', 'ce', 'pr', 'nd', 'pm', 'sm', 'eu', 'gd', 'tb', 'dy', 'ho', 'er', 'tm', 'yb', 'lu', 'hf', 'ta', 're', 'os', 'ir', 'pt', 'au', 'hg', 'tl', 'pb', 'bi', 'po', 'at', 'rn', 'fr', 'ra', 'ac', 'th', 'pa', 'np', 'pu', 'am', 'cm', 'bk', 'cf', 'es', 'lr', 'rf', 'db', 'sg', 'bh', 'hs', 'mt', 'ds', 'rg']

def split_line(input_str):
    tmp = ''
    input_str += ' '
    i = 0
    while i <= len(input_str) - 2:
        sub = input_str[i:i + 2]
        tmp_chr = input_str[i + 2] if i < len(input_str) - 2 else 'x'
        if sub in Elements_2 and (not ('9' > tmp_chr > '0' or tmp_chr == '%' or tmp_chr == 'x')):
            tmp += sub + ' '
            i = i + 1
        elif input_str[i] == '%':
            tmp += input_str[i:i + 3] + ' '
            i = i + 2
        elif sub in Elements_2_lower and (not ('9' > tmp_chr > '0' or tmp_chr == '%' or tmp_chr == 'x')):
            try:
                if input_str[i - 1] == '[' or input_str[i + 2] == ']':
                    tmp += sub + ' '
                    i = i + 1
                else:
                    tmp += input_str[i] + ' '
            except:
                tmp += input_str[i] + ' '
        else:
            tmp += input_str[i] + ' '
        i += 1
    return tmp.strip().replace('  ', ' ').split()
